# Progress log

### 2026-12-23 (Asia/Kolkata)
- Did: Checked for accepted CVPR 2027 workshops to present the GoPro paper. The official list is not posted yet, so nothing was shortlisted (report in docs/workshop_check_cvpr2027.md, in the project folder outside this repo).
- Status: On track
- Next: Re-run the workshop check in mid-January 2027, when workshop websites are due.
- Deadline: TMLR submission, mid-January 2027
- Blockers: CVPR 2027 workshop list not published.

### 2026-12-18 (Asia/Kolkata)
- Did: Added three slides to the ElevateX deck (docs/elevatex_ppt_v5.pdf/.pptx), built from docs/ALL_RESULTS_gopro_sidd_rain100h.md: "Three degradations, three regimes" (PSNR/LPIPS of D, G and the global blend on GoPro, SIDD, Rain100H), "No spatial gate beats a single global weight" (every gate's gain over the blend), and a technical backup after Thank you on the two-number rule.
- Status: On track
- Next: Update the Conclusions slide, whose "Next: heavy rain (Rain100H)" box is now out of date.
- Deadline: none known
- Blockers: none

### 2026-12-13 (Asia/Kolkata)
- Did: Copied the essential server files (68,142 files, 50 GB, Rain100H left out) into one folder and checked it against the originals; all but one file matched. Started the download to the laptop.
- Did: Checked the v1.5 Rain100H NAFNet config script (official GoPro recipe and network; SETUP OK on mock folders) and wrote Adi's run guide (docs/rain100h/Rain100H_NAFNet_run_guide_Adi_v1.5.pdf). IR-SDE on Rain100H ended at iteration 295,179 because of an epoch rounding quirk.
- Did: Found that copying the guide's step 2 box with its line breaks lost overwrote rain_split.py and the unused v1.4 config on the server with a conda error message; gave single-line commands instead. split.json is unchanged.
- Status: Slow
- Next: Adi runs the one-line v1.5 config command (needs SETUP OK), then starts NAFNet training once GPU 0 has room.
- Deadline: none known
- Blockers: GPU 0 has only about 14 GB free (another group's covert_fl job is using about 25 GB; we need 23,000 MiB). rain_split.py needs Ananth's original. Ananth must confirm v1.5 is final and that the IR-SDE convergence check is finished.
