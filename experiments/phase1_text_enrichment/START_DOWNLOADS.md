# Quick Start: Download All Datasets in Parallel

## What Will Be Downloaded

**Total size**: ~30-35GB
**Estimated time**: 10-30 minutes (depending on your GFibre speed)

### Datasets Being Downloaded Simultaneously:

1. **Project Gutenberg** (~50MB)
   - 20 classic books (philosophy, literature, science)
   - Parallel download of all books

2. **COCO train2017** (~18GB)
   - 118k images + captions
   - Image+Text alignment

3. **LibriSpeech train-clean-100** (~6.3GB)
   - 100 hours audiobooks + transcripts
   - Audio+Text alignment

4. **ESC-50 Environmental Sounds** (~600MB)
   - 50 categories of sounds
   - Need to match with images (manual step)

## Prerequisites

Install required Python packages:

```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate

pip install requests tqdm
```

## Launch Downloads (All at Once!)

```bash
cd /home/todd/olympus/models/BDH/experiments/phase1_text_enrichment/code

# Option 1: Run directly
python3 download_all_parallel.py

# Option 2: Run in background
nohup python3 download_all_parallel.py > ../downloads/download.log 2>&1 &

# Monitor progress
tail -f ../downloads/download.log
```

## What Happens

The script will:
1. ✅ Launch all downloads simultaneously (max 10 concurrent)
2. ✅ Show individual progress bars for each download
3. ✅ Retry failed downloads (up to 3 attempts)
4. ✅ Save results to `downloads/download_results.json`
5. ✅ Print summary when complete

## Download Locations

```
experiments/phase1_text_enrichment/downloads/
├── gutenberg/                  # 20 books
│   ├── gutenberg_84.txt
│   ├── gutenberg_1342.txt
│   └── ...
│
├── coco/                       # Images + annotations
│   ├── train2017.zip           # 18GB
│   └── annotations_trainval2017.zip
│
├── librispeech/                # Audio + transcripts
│   └── train-clean-100.tar.gz  # 6.3GB
│
├── esc50/                      # Environmental sounds
│   └── ESC-50/
│
└── download_results.json       # Summary
```

## After Downloads Complete

Next steps:
1. Extract COCO: `unzip train2017.zip`
2. Extract LibriSpeech: `tar -xzf train-clean-100.tar.gz`
3. Run processing scripts (coming next!)

## Troubleshooting

**Downloads fail?**
- Check internet connection
- Script auto-retries 3 times
- Check `downloads/download_results.json` for errors

**Out of disk space?**
- Need ~35GB free
- Check with: `df -h`

**Too slow?**
- Downloads run in parallel
- Your GFibre should max out (~1 Gbps)
- COCO is 18GB, will take longest

---

**Ready to start?** Just run:

```bash
cd /home/todd/olympus/models/BDH/experiments/phase1_text_enrichment/code
python3 download_all_parallel.py
```

Downloads will begin immediately! 🚀
