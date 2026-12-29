# RT-GENE preparation - started 3 December 2026

The MPIIFaceGaze baseline remains unchanged. RT-GENE is a separate experiment.
Preparation code now exists; no RT-GENE gaze model has been trained.

## Verified local result

The downloaded `s012_glasses.tar` matches the official MD5
`106bccc117f4664383916420cd594303`. The official license file also matches.
All **1,220 labels** matched their sparse frame IDs, and all **1,220 images**
produced valid 128 x 128 crops. Zero were rejected in this session. This is
preprocessing success, **not accuracy or generalization**.

Input images come from `inpainted/face_after_inpainting` (224 x 224 in s012).
Existing inpainting artifacts remain visible; we do not claim pristine eye texture.
The adapter uses MediaPipe IMAGE mode and the same six landmarks and
`landmarks6-face-v1` crop geometry as the app. The GUI's VIDEO tracking and image
quality gates are not reproduced by the training preprocessor. Filtering rates
must be reviewed across all subjects before finalizing the dataset.

Labels are parsed as `[head_phi, head_theta], [gaze_phi, gaze_theta]` in radians.
The upstream drawing function has image displacement
`dx=-cos(theta)*sin(phi), dy=-sin(theta)`. The project vector is therefore
`[cos(theta)*sin(phi), sin(theta), -cos(theta)*cos(phi)]`, yielding viewer yaw
`-phi` and pitch `theta`. No image rotation or 3D perspective normalization is
applied. Sign/order tests cover center, left, right, up and down.

Repeat sessions map to the same participant: **s014 -> s002**, **s015 -> s005**.
The split validator rejects these identities appearing in different splits.
This is preparation for a project-specific holdout, not an implementation of
the published official RT-GENE evaluation protocol.

## User steps in Kaggle

1. Create a **private** notebook named `RT-GENE-Preparation`.
2. Import `notebooks/RTGENE_Preparation_Kaggle.ipynb` from this project.
3. Attach `rtgene-preparation-code.zip` and `rtgene-s012-processed.zip` as private
   inputs. The processed ZIP includes the verified s012 crops and license;
   uploading the original 437 MB TAR again is unnecessary.
4. Enable Internet. Use accelerator **None** for this CPU preprocessing phase.
   Keep GPU time for the separate training notebook later.
5. Run setup and sample verification. The notebook supports both ZIP inputs and
   Kaggle-expanded folders. It checks the landmark asset hash and prepared sample.
6. Review available storage, then set `RUN_FULL_PREPARATION=True`. The script
   fetches the other labelled archives directly from Zenodo, one at a time,
   verifies checksums, prepares crops, and deletes only its own successfully
   processed archive-cache files. It requires 8 GiB free before each new archive.
7. Completed session outputs are reused. Download interruptions preserve `.partial`
   files; resumed HTTP ranges are checked, and an ignored Range response restarts
   that temporary download. If a preprocessing session is interrupted, its incomplete
   folder is preserved and must be moved aside before rerunning that session.
8. Save a private notebook version with outputs before ending the session.
   Optional full processed ZIP export is provided, with a free-space check.
9. Send `rtgene_preparation_summary.json` (or its printed contents). Next we will
   assemble participant-disjoint splits and prepare the separate Kaggle training
   experiment. `training_ready` intentionally remains **false** in this notebook.

Full collection download/preparation has not yet run on Kaggle. Only s012 real
preprocessing and synthetic downloader/reuse tests have passed locally. Other
sessions may reveal additional layout or detection issues; preserve failures.
Do not run the existing MPII notebook on these staging directories.

## Resume the downloaded checkpoint after a shutdown

Use [RTGENE_Resume_Kaggle.ipynb](../notebooks/RTGENE_Resume_Kaggle.ipynb) in a new
private Kaggle notebook. Attach only `rtgene-resume-1796301577.zip` as a private
input. It restores both ZIP and Kaggle-expanded forms before setup, verifies
s000=5,563, s001=11,947, s002=5,865 and s012=1,220, and retains the 336 MiB s003
partial download. Enable Internet, keep accelerator None, run restore/setup/
verification, then set `RUN_RESUME=True` in the preparation cell.

The restore utility refuses to overwrite differing working files. A completed
restore marker makes subsequent executions preserve newer download progress.
Completed sessions are reused; the server must support Range for a partial
download to continue. A 200 response restarts only that archive. The backup is
not a trained model. If Quick Save fails, create/download a new private backup
before closing the session; the notebook includes a disabled backup cell.

The resume notebook is specifically checked against the named snapshot. Later
snapshots may contain additional sessions; adjust expected counts only after
reviewing their completion reports. Full cloud execution remains unverified.

## Reproduce the local session if needed

Use a new output directory (existing completed results are preserved):

```powershell
python scripts/preprocess_rtgene_session.py --archive "C:\Users\mdkai\Downloads\s012_glasses.tar" --license "C:\Users\mdkai\Downloads\LICENSE.txt" --model models/face_landmarker.task --output data/rtgene_sessions/s012
```

Output includes `samples.csv`, `images/`, `session.json`, the original license
and a rejection report. There is no `dataset.json` train-ready completion marker,
and no random single-subject train/test split. A `--limit` check samples evenly
through the session, is explicitly marked as sampled and cannot be reused as a
completed full session.

## Sources and evidence

- [Official dataset, annotations, checksums and participant repeats](https://zenodo.org/records/2529036)
- [Upstream label loader, pinned v5.0.0](https://github.com/Tobias-Fischer/rt_gene/blob/v5.0.0/rt_gene_model_training/pytorch/rtgene_dataset.py)
- [Upstream angle projection, pinned v5.0.0](https://github.com/Tobias-Fischer/rt_gene/blob/v5.0.0/rt_gene/src/rt_gene/gaze_tools.py)
- [Local aggregate preparation report](results/rtgene_20261203/s012_preparation.json)

Dataset-derived crops, raw images and archives remain private and excluded from
Git. Retain the supplied CC BY-NC-SA 4.0 license and paper attribution. The current
code uses the dataset to prepare a project face-image regressor; it does not
reproduce the original RT-GENE eye/head-pose network.
