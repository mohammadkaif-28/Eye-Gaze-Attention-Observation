from datetime import datetime, timezone
from fractions import Fraction
import csv
import json
from pathlib import Path
import time
import traceback
import uuid
from threading import Event
import av
import cv2
from PySide6 import QtCore, QtGui, QtWidgets as W
from .core import DIRECTIONS, Observation, Timeline, summarize, timestamp
from .storage import Store
from .video import saved_frames, camera_frames, resize
from .vision import Estimator, session_thresholds
from .eye_state import eye_features, classify_eye_states
from .homefy import HOMEFY, FacialSession
from .calibration import RecordedCalibration, FivePointCalibration, StableFivePointCalibration, DEFAULT_POINTS
from .eye_visibility import CONSERVATIVE, EXPERIMENTAL, ONE_EYE


class Worker(QtCore.QThread):
    preview = QtCore.Signal(object,str)
    result = QtCore.Signal(object,object,str)

    def __init__(self, root, source, checkpoint, recording, input_profile=None, threshold=15, calibration_window=None, eye_visibility=CONSERVATIVE, combined=False, *, vertical_threshold=None, five_windows=None, portrait_detail=False, auto_stable=False):
        super().__init__()
        self.root,self.source,self.checkpoint,self.recording=root,source,checkpoint,recording
        self.input_profile, self.threshold = input_profile, threshold
        self.calibrate_requested = Event()
        self.calibration_window = calibration_window
        self.five_windows = five_windows
        self.auto_stable = auto_stable
        self.portrait_detail = bool(five_windows is not None and portrait_detail)
        self.eye_visibility = eye_visibility
        self.combined = combined
        self.vertical_threshold = vertical_threshold

    def run(self):
        timeline=Timeline()
        estimator=container=frames=facial=None
        error=""
        processed_frames=0; processing_seconds=0.; first_frame_time=None; last_frame_time=None
        metadata=dict(source=str(self.source),created_utc=datetime.now(timezone.utc).isoformat(),
            estimator="trained gaze model" if self.checkpoint else "landmark heuristic",
            checkpoint=str(self.checkpoint or ""),consent_confirmed=True,
            direction_convention="unmirrored viewer image",optional_targets="not configured")
        try:
            live=isinstance(self.source,int)
            calibration=None
            if self.five_windows is not None:
                if live or not self.checkpoint or self.calibration_window is not None:
                    raise ValueError("Five-point mode requires a recorded video, a trained model and no other calibration.")
                mode = StableFivePointCalibration if self.auto_stable else FivePointCalibration
                calibration = mode(self.five_windows)
            elif self.calibration_window is not None:
                if live or not self.checkpoint:
                    raise ValueError("A recorded calibration interval requires a video and a trained checkpoint")
                calibration=RecordedCalibration(*self.calibration_window)
                metadata["recorded_center_calibration_interval"]=[calibration.start,calibration.end]
                metadata["observation_starts_at_seconds"]=calibration.end
            eye_samples = []
            if self.combined and not live:
                facial = FacialSession()
            options = {"face_matrices": True} if facial else {}
            if self.vertical_threshold is not None:
                options["vertical_threshold"] = self.vertical_threshold
            estimator=Estimator(self.root/"models"/"face_landmarker.task",self.checkpoint,self.input_profile,self.threshold,self.eye_visibility, **options)
            frames=camera_frames(self.source,self.isInterruptionRequested) if live else saved_frames(self.source)
            if live:
                container=av.open(str(self.recording),mode="w")
                stream=container.add_stream("mpeg4",rate=30)
                stream.width,stream.height=640,480
                stream.pix_fmt="yuv420p"
                stream.time_base=Fraction(1,1000)
                stream.codec_context.time_base=Fraction(1,1000)
                metadata["review_video"]=str(self.recording)
            else:
                metadata["review_video"]=str(Path(self.source).resolve())
            last_preview=-1
            for start,end,frame in frames:
                if self.isInterruptionRequested(): break
                original = frame
                frame = resize(frame, portrait_detail=True) if self.portrait_detail else resize(frame)
                if not processed_frames:
                    metadata["portrait_detail"] = self.portrait_detail
                    metadata["analysis_size_wh"] = list(frame.shape[1::-1])
                if self.calibrate_requested.is_set():
                    self.calibrate_requested.clear()
                    estimator.begin_calibration()
                phase=calibration.before_frame(estimator,start) if calibration else "observation"
                tick=time.perf_counter()
                obs,annotated=estimator.process(frame,start)
                if facial:
                    face_status = facial.process(original, start, end, estimator.face_result)
                    if calibration:
                        eye_samples.append(eye_features(estimator.face_result, original.shape))
                if calibration:
                    obs=calibration.observation(obs,phase)
                processing_seconds+=time.perf_counter()-tick; processed_frames+=1
                if first_frame_time is None: first_frame_time=start
                last_frame_time=end
                if live:
                    encoded=av.VideoFrame.from_ndarray(cv2.resize(frame,(640,480)),format="bgr24")
                    encoded.pts=round(start*1000); encoded.time_base=Fraction(1,1000)
                    for packet in stream.encode(encoded): container.mux(packet)
                timeline.add(start,end,obs)
                if start-last_preview >= .1:
                    if isinstance(calibration, FivePointCalibration):
                        state = "Five-point active" if calibration.points else f"Five-point setup: {phase}"
                        detail = estimator.diagnostic_status(state)
                    else:
                        detail = estimator.diagnostic_status()
                    if facial:
                        detail += f" | Homefy face: {face_status}"
                    self.preview.emit(annotated.copy(),f"{timestamp(start)} | {obs.direction} | {obs.status} | {obs.reason}"+("\n"+detail if detail else ""))
                    last_preview=start
            if calibration and not self.isInterruptionRequested():
                calibration.finish(estimator,last_frame_time)
            if facial and processed_frames:
                metadata["homefy"] = facial.finish()
                metadata["homefy"]["shared_landmarks"] = True
                if calibration and not self.isInterruptionRequested():
                    center = (calibration.windows["center"] if self.five_windows else
                              [calibration.start, calibration.end])
                    score_start = calibration.first_scored if self.five_windows else calibration.end
                    metadata["homefy"]["eye_trial"] = classify_eye_states(
                        metadata["homefy"]["frames"], eye_samples, center, score_start)
            metadata["stopped_by_user"]=self.isInterruptionRequested()
        except Exception as exc:
            error=f"{type(exc).__name__}: {exc}"
            metadata["error"]=error
            (self.root/"sessions").mkdir(exist_ok=True)
            with (self.root/"sessions"/"errors.log").open("a",encoding="utf-8") as log:
                log.write(traceback.format_exc()+"\n")
        finally:
            duration=(last_frame_time-first_frame_time) if processed_frames else 0
            metadata.update(processed_frames=processed_frames,
                processed_frames_per_source_second=processed_frames/duration if duration>0 else None,
                estimator_processing_fps=processed_frames/processing_seconds if processing_seconds>0 else None,
                timing_note="Source-time processed FPS includes camera stalls; estimator throughput excludes capture, encoding and display. Session includes calibration.")
            if estimator:
                metadata.update(estimator.model_metadata())
            if isinstance(calibration, FivePointCalibration):
                metadata["five_point_calibration"] = calibration.report()
                metadata["observation_starts_at_seconds"] = calibration.first_scored
                metadata["fixed_thresholds_active"] = False
                if not calibration.points:
                    timeline = Timeline()
            for obj in (frames,estimator,facial):
                if obj:
                    try: obj.close()
                    except Exception: pass
            if container:
                try:
                    for packet in stream.encode(): container.mux(packet)
                    container.close()
                except Exception as exc:
                    error += f" Recording finalization failed: {exc}"
            self.result.emit(timeline.finish(),metadata,error)


class Window(W.QMainWindow):
    def __init__(self,root):
        super().__init__()
        self.root=root
        self.store=Store(root/"sessions"/"observations.sqlite3")
        self.homefy_frames = {}
        self.worker=None; self.session=None; self.intervals=[]; self.review_frames=None
        self.setWindowTitle("Eye Gaze · Observation & Review")
        self.resize(1200,850)
        main=W.QWidget(); self.setCentralWidget(main); layout=W.QVBoxLayout(main)
        title=W.QLabel("Eye Gaze & Visual Attention — observation workspace")
        title.setStyleSheet("font-size:22px;font-weight:600;color:#176c74;padding:8px")
        layout.addWidget(title)
        layout.addWidget(W.QLabel("Estimated direction is not an attention score, eye-contact measure or diagnosis. Verify observations against video."))
        self.consent=W.QCheckBox("Parent/guardian consent confirmed; I am authorised to process this session")
        layout.addWidget(self.consent)
        controls=W.QHBoxLayout(); layout.addLayout(controls)
        self.session_id=W.QLineEdit(); self.session_id.setPlaceholderText("Shared session ID (optional; otherwise generated)")
        controls.addWidget(self.session_id)
        self.camera_index=W.QSpinBox(); self.camera_index.setRange(0,10)
        controls.addWidget(W.QLabel("Camera")); controls.addWidget(self.camera_index)
        self.camera_button=W.QPushButton("Start webcam + local recording")
        self.combined = W.QCheckBox("Homefy (video)")
        self.combined.setChecked((HOMEFY / "engine.py").is_file())
        controls.addWidget(self.combined)
        self.video_button=W.QPushButton("Analyse video")
        self.stop_button=W.QPushButton("Stop"); self.stop_button.setEnabled(False)
        for b in (self.camera_button,self.video_button,self.stop_button): controls.addWidget(b)
        self.camera_button.clicked.connect(lambda:self.start(self.camera_index.value()))
        self.video_button.clicked.connect(self.choose_video)
        self.stop_button.clicked.connect(self.stop)
        modelrow=W.QHBoxLayout(); layout.addLayout(modelrow)
        self.checkpoint=W.QLineEdit(); self.checkpoint.setPlaceholderText("Optional trained .pt or .onnx; blank uses landmark baseline")
        reference = root / "runs/onnx_fp32_20261210/resnet18_v2/model.onnx"
        if self.combined.isChecked() and reference.is_file():
            self.checkpoint.setText(str(reference))
        modelrow.addWidget(self.checkpoint)
        pick=W.QPushButton("Select trained model"); modelrow.addWidget(pick)
        pick.clicked.connect(self.pick_model)
        self.model_button=pick
        options=W.QHBoxLayout(); layout.addLayout(options)
        self.crop_profile=W.QComboBox()
        for label,value in (("Auto: checkpoint metadata",None),("Columbia eye (legacy checkpoint)","columbia-eye-v1"),("Legacy face checkpoint","legacy-face-v1")):
            self.crop_profile.addItem(label,value)
        options.addWidget(W.QLabel("Model input")); options.addWidget(self.crop_profile)
        thresholds = W.QHBoxLayout()
        layout.addLayout(thresholds)
        thresholds.addWidget(W.QLabel("Gaze thresholds (trained model)"))
        self.horizontal_threshold = W.QDoubleSpinBox()
        self.vertical_threshold = W.QDoubleSpinBox()
        for name, spin in (("Horizontal (left/right)", self.horizontal_threshold),
                           ("Vertical (up/down)", self.vertical_threshold)):
            spin.setRange(.1, 45)
            spin.setDecimals(2)
            spin.setSuffix("°")
            spin.setAccessibleName(name)
            thresholds.addWidget(W.QLabel(name))
            thresholds.addWidget(spin)
        self.baseline_button = W.QPushButton("Baseline 15° / 15°")
        self.trial_button = W.QPushButton("Experimental 10° / 15°")
        self.baseline_button.clicked.connect(lambda: self.set_thresholds(15, 15))
        self.trial_button.clicked.connect(lambda: self.set_thresholds(10, 15))
        self.set_thresholds(15, 15)
        thresholds.addWidget(self.baseline_button)
        thresholds.addWidget(self.trial_button)
        thresholds.addStretch()
        self.checkpoint.textChanged.connect(self.update_threshold_controls)
        self.calibrate_button=W.QPushButton("Calibrate center (3 sec)"); self.calibrate_button.setEnabled(False)
        self.calibrate_button.clicked.connect(self.calibrate_center); options.addWidget(self.calibrate_button)
        videocal=W.QHBoxLayout(); layout.addLayout(videocal)
        self.video_calibration=W.QCheckBox("Recorded video: use a known center-only interval")
        self.video_calibration.setToolTip("Select only a segment where the participant is known to look at the camera lens. This segment and earlier frames are not scored. Leave unchecked if no such segment exists.")
        videocal.addWidget(self.video_calibration)
        self.calibration_from=W.QDoubleSpinBox(); self.calibration_to=W.QDoubleSpinBox()
        for spin in (self.calibration_from,self.calibration_to):
            spin.setRange(0,86400); spin.setDecimals(2); spin.setSuffix(" s"); spin.setEnabled(False)
        self.calibration_to.setValue(5)
        videocal.addWidget(W.QLabel("Start")); videocal.addWidget(self.calibration_from)
        videocal.addWidget(W.QLabel("End")); videocal.addWidget(self.calibration_to)
        self.video_calibration.toggled.connect(self.calibration_from.setEnabled)
        self.video_calibration.toggled.connect(self.calibration_to.setEnabled)
        self.eye_visibility=W.QComboBox()
        self.eye_visibility.addItem("Eyes: conservative",CONSERVATIVE)
        self.eye_visibility.addItem("Eyes: experimental aperture",EXPERIMENTAL)
        self.eye_visibility.addItem("Eyes: at least one open (experimental)", ONE_EYE)
        self.eye_visibility.setMaximumWidth(220)
        self.eye_visibility.setAccessibleName("Eye visibility policy")
        self.eye_visibility.setToolTip("Experimental mode permits partially open eyes for a trained image model, retaining a minimum opening. It does not use heuristic iris-position agreement as a gate. Accuracy and closed-eye rejection still need independent validation.")
        videocal.addWidget(self.eye_visibility)
        multi = W.QHBoxLayout()
        layout.addLayout(multi)
        self.five_mode = W.QCheckBox("Five-point calibration (video, experimental)")
        self.five_edit = W.QPushButton("Set hold times...")
        self.portrait_detail = W.QCheckBox("Portrait detail (up to 720 px)")
        self.portrait_detail.setChecked(True)
        self.portrait_detail.setToolTip("Keep more pixels for small eyes. May increase CPU load and change blink rejection.")
        self.auto_stable = W.QCheckBox("Auto stable holds (2 s)")
        self.auto_stable.setToolTip("Find a steady 2 s interval inside each target range. "
                                    "Scoring still starts after the last original range.")
        self.five_info = W.QLabel()
        self.five_windows = dict(DEFAULT_POINTS)
        for widget in (self.five_mode, self.five_edit, self.auto_stable, self.portrait_detail, self.five_info):
            multi.addWidget(widget)
        multi.addStretch()
        self.five_edit.clicked.connect(self.edit_points)
        self.five_mode.toggled.connect(self.update_threshold_controls)
        self.update_threshold_controls()
        split=W.QSplitter(); layout.addWidget(split,1)
        self.preview=W.QLabel("Load a recorded video or start a consented session")
        self.preview.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(480,300)
        self.preview.setStyleSheet("background:#12252b;color:#e0eff0;border-radius:8px")
        split.addWidget(self.preview)
        self.summary=W.QTextBrowser(); self.summary.setMinimumWidth(300); split.addWidget(self.summary)
        self.status=W.QLabel("Ready · Offline analysis after model installation")
        self.status.setWordWrap(True); layout.addWidget(self.status)
        row=W.QHBoxLayout(); layout.addLayout(row)
        self.history=W.QComboBox(); row.addWidget(self.history,1)
        for label,callback in (("Open session",self.open_session),("Load Homefy timeline",self.load_homefy_timeline),("Play / pause review",self.toggle_play),
                               ("Export JSON",lambda:self.export("json")),("Export CSV",lambda:self.export("csv")),
                               ("Delete session",self.delete_session)):
            button=W.QPushButton(label); button.clicked.connect(callback); row.addWidget(button)
        self.table=W.QTableWidget(0,7)
        layout.addWidget(W.QLabel("Each table row is a time interval, not a video frame. Direction percentages are time distribution, not accuracy."))
        self.table.setHorizontalHeaderLabels(["Start","End","Machine direction","Tracking","Quality","Reason","Therapist review (separate)"])
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.ResizeToContents)
        self.table.cellClicked.connect(self.seek)
        layout.addWidget(self.table,1)
        notes=W.QHBoxLayout(); layout.addLayout(notes)
        self.decision=W.QComboBox(); self.decision.addItems(["annotated","accepted","corrected","dismissed"])
        self.corrected=W.QComboBox(); self.corrected.addItems(["indeterminate",*DIRECTIONS])
        self.note=W.QLineEdit(); self.note.setPlaceholderText("Therapist note: machine observations remain unchanged")
        save=W.QPushButton("Save review"); save.clicked.connect(self.save_review)
        for widget in (self.decision,self.corrected,self.note,save): notes.addWidget(widget)
        self.timer=QtCore.QTimer(self); self.timer.setSingleShot(True); self.timer.timeout.connect(self.next_frame)
        self.refresh_history()

    def notify(self,exc):
        W.QMessageBox.warning(self,"Observation workspace",str(exc))

    def refresh_history(self):
        self.history.clear(); self.history.addItems([r[0] for r in self.store.sessions()])

    def pick_model(self):
        path,_=W.QFileDialog.getOpenFileName(self,"Select project checkpoint",str(self.root/"runs"),"Gaze models (*.pt *.onnx)")
        if path: self.checkpoint.setText(path)

    def choose_video(self):
        if not self.consent.isChecked(): return self.notify("Confirm consent before opening a video.")
        path,_=W.QFileDialog.getOpenFileName(self,"Select video","","Videos (*.mp4 *.avi *.mov *.mkv *.webm);;All files (*)")
        if path: self.start(path)

    def set_thresholds(self, horizontal, vertical):
        self.horizontal_threshold.setValue(horizontal)
        self.vertical_threshold.setValue(vertical)

    def edit_points(self):
        dialog = W.QDialog(self)
        dialog.setWindowTitle("Five-point calibration | Recorded video")
        grid = W.QGridLayout(dialog)
        hint = ("Auto selects 2 steady seconds per range." if self.auto_stable.isChecked()
                else "Use known steady holds.")
        grid.addWidget(W.QLabel(hint + " Left/right refer to the unmirrored video.\n"
                                "Use at least 2 seconds per hold. Only later frames are scored."), 0, 0, 1, 3)
        grid.addWidget(W.QLabel("Start (s)"), 1, 1)
        grid.addWidget(W.QLabel("End (s)"), 1, 2)
        fields = {}
        for row, (key, times) in enumerate(self.five_windows.items(), 2):
            grid.addWidget(W.QLabel(key.title()), row, 0)
            fields[key] = []
            for col, value in enumerate(times, 1):
                spin = W.QDoubleSpinBox()
                spin.setRange(0, 86400)
                spin.setDecimals(2)
                spin.setValue(value)
                spin.setAccessibleName(key + (" start" if col == 1 else " end"))
                grid.addWidget(spin, row, col)
                fields[key].append(spin)
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        def apply():
            times = {k: tuple(s.value() for s in pair) for k, pair in fields.items()}
            try:
                FivePointCalibration(times)
            except ValueError as exc:
                return self.notify(exc)
            self.five_windows = times
            self.update_threshold_controls()
            dialog.accept()
        buttons.accepted.connect(apply)
        buttons.rejected.connect(dialog.reject)
        grid.addWidget(buttons, 7, 0, 1, 3)
        dialog.exec()

    def update_threshold_controls(self):
        enabled = self.checkpoint.isEnabled() and bool(self.checkpoint.text().strip())
        idle = self.checkpoint.isEnabled()
        if not self.checkpoint.text().strip():
            self.five_mode.setChecked(False)
        five = self.five_mode.isChecked()
        self.five_mode.setEnabled(enabled)
        self.auto_stable.setEnabled(enabled and five)
        self.five_edit.setEnabled(enabled and five)
        self.portrait_detail.setEnabled(enabled and five)
        if five:
            self.video_calibration.setChecked(False)
        self.video_calibration.setEnabled(idle and not five)
        self.camera_button.setEnabled(idle and not five)
        self.five_info.setText("   ".join(f"{key.title()} {a:g}-{b:g}s" for key, (a,b)
                                         in self.five_windows.items()) if five else "")
        enabled = enabled and not five
        for widget in (self.horizontal_threshold, self.vertical_threshold,
                       self.baseline_button, self.trial_button):
            widget.setEnabled(enabled)

    def start(self,source):
        if not self.consent.isChecked(): return self.notify("Confirm consent before starting.")
        if self.worker and self.worker.isRunning(): return
        self.pause_review()
        session=self.session_id.text().strip() or "S-"+datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6]
        if session in [r[0] for r in self.store.sessions()]: return self.notify("Session ID already exists. Choose a unique shared ID.")
        recording=self.root/"sessions"/(uuid.uuid4().hex+".mp4")
        if self.eye_visibility.currentData()!=CONSERVATIVE and not self.checkpoint.text().strip():
            return self.notify("Experimental eye visibility requires a trained model.")
        calibration_window=None
        if not isinstance(source,int) and self.video_calibration.isChecked():
            if not self.checkpoint.text().strip(): return self.notify("Select a trained model for center calibration.")
            calibration_window=(self.calibration_from.value(),self.calibration_to.value())
            try: RecordedCalibration(*calibration_window)
            except ValueError as exc: return self.notify(exc)
        self.homefy_frames.clear()
        self.session=session
        self.intervals = []
        self.table.setRowCount(0)
        self.summary.clear()
        self.worker=Worker(self.root,source,self.checkpoint.text().strip() or None,recording,self.crop_profile.currentData(),
                           self.horizontal_threshold.value(), calibration_window, self.eye_visibility.currentData(),
                           self.combined.isChecked() and not isinstance(source,int),
                           vertical_threshold=self.vertical_threshold.value(),
                           five_windows=dict(self.five_windows) if self.five_mode.isChecked() else None,
                           auto_stable=self.five_mode.isChecked() and self.auto_stable.isChecked(),
                           portrait_detail=self.portrait_detail.isChecked())
        self.worker.preview.connect(self.show_frame)
        self.worker.result.connect(self.completed)
        self.worker.finished.connect(lambda:self.busy(False))
        self.busy(True); self.worker.start()

    def busy(self,active):
        for widget in (self.camera_button,self.video_button,self.model_button,self.checkpoint,self.session_id,self.crop_profile): widget.setEnabled(not active)
        self.update_threshold_controls()
        self.combined.setEnabled(not active)
        self.stop_button.setEnabled(active)
        self.calibrate_button.setEnabled(bool(active and self.worker and self.worker.checkpoint and isinstance(self.worker.source,int)))
        self.eye_visibility.setEnabled(not active)
        for spin in (self.calibration_from,self.calibration_to): spin.setEnabled(not active and self.video_calibration.isChecked())

    def calibrate_center(self):
        if self.worker and self.worker.isRunning() and self.worker.checkpoint:
            self.worker.calibrate_requested.set()

    def stop(self):
        if self.worker: self.worker.requestInterruption()

    @QtCore.Slot(object,str)
    def show_frame(self,frame,status=""):
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        image=QtGui.QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QtGui.QImage.Format.Format_RGB888).copy()
        self.preview.setPixmap(QtGui.QPixmap.fromImage(image).scaled(self.preview.size(),QtCore.Qt.AspectRatioMode.KeepAspectRatio,QtCore.Qt.TransformationMode.SmoothTransformation))
        if status: self.status.setText(status)

    @QtCore.Slot(object,object,str)
    def completed(self,intervals,metadata,error):
        try:
            if intervals:
                self.store.save(self.session,metadata,intervals)
                self.refresh_history(); self.history.setCurrentText(self.session)
                self.display(self.session)
                self.status.setText("Partial session saved" if error else "Session saved · click an interval to review")
            else:
                self.session = None
                self.history.setCurrentIndex(-1)
                self.metadata = {}
                self.status.setText("No session saved. Check the recording and calibration settings.")
                if error:
                    self.summary.setPlainText(f"Analysis failed: {Path(metadata['source']).name}\n\n{error}")
            if error: self.notify(error)
        except Exception as exc: self.notify(f"Could not save session: {exc}")

    def open_session(self):
        if self.worker and self.worker.isRunning(): return self.notify("Stop analysis before opening another session.")
        if self.history.currentText():
            try: self.display(self.history.currentText())
            except Exception as exc: self.notify(exc)

    def display(self,session):
        self.pause_review()
        if session != self.session:
            self.homefy_frames.clear()
        self.metadata,self.intervals=self.store.load(session); self.session=session
        report=summarize(self.intervals)
        lines=["MACHINE SESSION SUMMARY",f"Session: {session}",f"Total: {report['total_duration']:.2f}s",
               f"Analysable: {report['analysable_duration']:.2f}s",f"Unavailable: {report['unavailable_duration']:.2f}s",
               f"Gaze shifts: {report['gaze_shift_count']}",f"Mean valid interval: {report['average_valid_interval']:.2f}s",
               f"Median valid interval: {report['median_valid_interval']:.2f}s","", "Percent of analysable time:"]
        lines += [f"{d}: {v['seconds']:.2f}s ({v['percent']:.1f}%)" for d,v in report["directions"].items()]
        lines += ["",f"Table intervals: {len(self.intervals)}",f"Processed video frames: {self.metadata.get('processed_frames','not recorded')}",
                  "Direction percentages describe time, NOT accuracy.",
                  "Left/right refer to the unmirrored image, not the participant's own left/right."]
        if self.metadata.get("checkpoint"):
            lines.append("Gaze runtime: " + self.metadata.get("gaze_runtime", "unrecorded"))
            horizontal, vertical = session_thresholds(self.metadata)
            center=self.metadata.get("center_yaw_pitch_deg")
            lines += ["Center calibration: NONE" if center is None else f"Center reference: yaw {center[0]:+.2f}, pitch {center[1]:+.2f} deg",
                      f"Thresholds: horizontal {horizontal}°, vertical {vertical}°"
                      if None not in (horizontal, vertical) else "Thresholds: not recorded"]
            if self.metadata.get("five_point_calibration"):
                start = self.metadata["observation_starts_at_seconds"]
                lines[-2:] = ["Five-point calibration (experimental) | fixed thresholds off",
                              f"Scoring starts at {start:.2f} s. Earlier frames excluded."]
                fit = self.metadata["five_point_calibration"]
                if fit.get("selection_method"):
                    lines.append("Auto stable holds (seconds)")
                    for key, (a, b) in fit["windows_seconds"].items():
                        lines.append(f"{key.title()} {a:.2f} - {b:.2f}")
                lines[4] = f"Unavailable after calibration: {max(0, report['unavailable_duration']-start):.2f}s"
            lines += ["Eye visibility: " + self.metadata.get("eye_visibility_policy",{}).get("name",CONSERVATIVE)]
            if self.metadata.get("recorded_center_calibration_interval"):
                lines += [f"Calibration interval: {self.metadata['recorded_center_calibration_interval']} seconds; these and earlier frames are unscored."]
        lines += ["",report["confidence_note"],"", "Targets: not calibrated; person/object attribution unavailable."]
        combined = self.metadata.get("homefy")
        if combined:
            self.homefy_frames.clear()
            frames = combined["frames"]
            trial = combined.get("eye_trial")
            if trial and trial["available"]:
                times = trial["durations_s"]
                count = sum(e["type"] == "blink_candidate" for e in trial["events"])
                lines[2:2] = [
                    f"Eye-state trial after calibration | {count} blink candidates",
                    "  ".join(f"{state}: {times.get(state,0):.2f}s" for state in
                              ("open", "closed", "uncertain", "unavailable")),
                    "Experimental bilateral estimates. Gaze and original Homefy labels unchanged."]
            elif trial:
                lines.append("Eye-state trial unavailable: " + trial["reason"])
            lines[2:2] = [f"Homefy: {len(frames)} frames, {len(combined['events'])} facial events",
                          f"Both eyes labelled closed: {sum(f['end_s'] - f['start_s'] for f in frames if f['left_eye'] == f['right_eye'] == 'closed'):.2f} s"]
            pos = 0
            for frame in frames:
                start = frame["start_s"]
                while pos + 1 < len(self.intervals) and self.intervals[pos].end <= start + 1e-8:
                    pos += 1
                score = frame["reliability_score"]
                self.homefy_frames[round(start, 8)] = (
                    f"Shared gaze: {self.intervals[pos].direction} | Homefy face: {frame['status']} "
                    f"| Eyes L/R: {frame['left_eye']} / {frame['right_eye']} "
                    + (f"| Eye trial: {frame['eye_trial']} " if "eye_trial" in frame else "")
                    + f"| Face reliability: {score if score is not None else 'unavailable'} "
                    f"| Face reason: {frame['reasons'] or 'none'}")
            if trial and trial["available"]:
                lines.append("Experimental bilateral events")
                for event in trial["events"]:
                    lines.append(f"{event['start_s']:.2f}-{event['end_s']:.2f}s  {event['type']}")
            lines.append("Homefy facial events")
            for event in combined["events"]:
                lines.append(f"{event['start_ms']/1000:.2f}s  {event['side']} {event['type']}  {event['note'] or ''}")
        self.summary.setPlainText("\n".join(lines))
        reviews={r["observation_id"]:r for r in self.store.reviews(session)}
        self.table.setRowCount(len(self.intervals))
        for n,interval in enumerate(self.intervals):
            record=interval.record(session,n)
            values=[record["timestamp_start"],record["timestamp_end"],interval.direction,interval.status,
                    f"{record['confidence_label']} ({interval.confidence:.2f})",interval.reason,
                    json.dumps(reviews[n],ensure_ascii=False) if n in reviews else "Not reviewed"]
            for col,value in enumerate(values): self.table.setItem(n,col,W.QTableWidgetItem(value))

    def load_homefy_timeline(self):
        if self.worker and self.worker.isRunning():
            return self.notify("Stop analysis before reviewing.")
        if not self.session:
            return self.notify("Open the matching saved gaze session first.")
        path, _ = W.QFileDialog.getOpenFileName(self, "Open aligned Homefy timeline", "", "CSV (*.csv)")
        if not path:
            return
        try:
            frames = {}
            with open(path, newline="", encoding="utf-8-sig") as file:
                for row in csv.DictReader(file):
                    if row["session_id"] != self.session:
                        raise ValueError("Choose the timeline for the open gaze session.")
                    start = round(float(row["start_s"]), 8)
                    if start in frames:
                        raise ValueError("Duplicate frame timestamp.")
                    mode = "Shared" if "homefy_original_ms" not in row else "Independent"
                    score = format(float(row["face_score"]), ".3f") if row["face_score"] else "unavailable"
                    frames[start] = (
                        f"{mode} gaze: {row['gaze_direction']} | Homefy face: {row['face_status']} "
                        f"| Eyes L/R: {row['left_eye']} / {row['right_eye']} "
                        f"| Face reliability: {score} "
                        f"| Face reason: {row['face_reasons'] or 'none'}"
                    )
            if not frames or len(frames) != self.metadata.get("processed_frames"):
                raise ValueError("Frame count differs from the open gaze session.")
            self.homefy_frames = frames
            self.seek(max(0, self.table.currentRow()))
        except (OSError, ValueError, KeyError, csv.Error) as exc:
            self.notify(f"Could not load Homefy timeline: {exc}")

    def review_text(self, start):
        text = f"Review {timestamp(start)}"
        if self.homefy_frames:
            text += " | " + self.homefy_frames.get(round(start, 8), "No aligned Homefy frame")
        return text

    def pause_review(self):
        self.timer.stop()
        if self.review_frames:
            self.review_frames.close(); self.review_frames=None

    def seek(self,row,column=0):
        if self.worker and self.worker.isRunning(): return
        self.pause_review()
        if not 0 <= row < len(self.intervals): return
        try:
            target=self.intervals[row].start
            self.review_frames=saved_frames(self.metadata["review_video"])
            for start,end,frame in self.review_frames:
                if end>target:
                    self.show_frame(frame,self.review_text(start))
                    break
            self.playback_position=target
        except Exception as exc:
            self.pause_review(); self.notify(f"Review video unavailable: {exc}. Keep the source video at its original path.")

    def toggle_play(self):
        if self.worker and self.worker.isRunning(): return
        if self.timer.isActive(): self.timer.stop(); return
        if not self.review_frames:
            self.seek(max(0,self.table.currentRow()))
        if self.review_frames: self.next_frame()

    def next_frame(self):
        try:
            start,end,frame=next(self.review_frames)
            self.show_frame(frame,self.review_text(start))
            self.timer.start(max(1,round((end-start)*1000)))
        except StopIteration: self.pause_review()
        except Exception as exc:
            self.pause_review(); self.notify(exc)

    def save_review(self):
        if not self.session or self.table.currentRow()<0: return self.notify("Select an interval first.")
        if self.worker and self.worker.isRunning(): return self.notify("Stop analysis before reviewing.")
        try:
            self.store.review(self.session,self.table.currentRow(),self.decision.currentText(),self.corrected.currentText(),self.note.text())
            self.display(self.session); self.note.clear()
        except Exception as exc: self.notify(exc)

    def export(self,extension):
        if not self.session: return self.notify("Open a saved session first.")
        if self.worker and self.worker.isRunning(): return self.notify("Stop analysis before exporting.")
        source = Path(str(self.metadata.get("source", ""))).name
        title = f"Export {self.session} | {source}"
        path,_=W.QFileDialog.getSaveFileName(self,title,f"observations.{extension}",f"{extension.upper()} (*.{extension})")
        if path:
            try:
                self.store.export(self.session,path)
                self.status.setText("Exported. JSON includes separate therapist reviews; CSV contains machine observations.")
            except Exception as exc: self.notify(exc)

    def delete_session(self):
        if self.worker and self.worker.isRunning(): return
        if not self.session: return
        if W.QMessageBox.question(self,"Delete session","Delete observations and reviews? Source/recorded video remains on disk; manage its retention separately.") != W.QMessageBox.StandardButton.Yes: return
        try:
            self.store.delete(self.session); self.session=None; self.intervals=[]
            self.pause_review(); self.table.setRowCount(0); self.summary.clear(); self.refresh_history()
        except Exception as exc: self.notify(exc)

    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():
            self.stop(); self.status.setText("Stopping safely. Close again after the session is saved."); event.ignore(); return
        self.pause_review(); self.store.close(); event.accept()


def run(root):
    app=W.QApplication.instance() or W.QApplication([])
    app.setStyle("Fusion")
    window=Window(root); window.show()
    app.exec()
