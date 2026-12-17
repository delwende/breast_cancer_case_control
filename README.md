# Case vs control mammogram classifier (first version)

Three scripts, run in order. Every path is an argument, so they run on your machine.

```
pip install -r requirements.txt

# 1. look at what is there, then copy the files you want into a working folder
python prepare_data.py --src /path/to/raw --dst /path/to/work_cpr --dry-run
python prepare_data.py --src /path/to/raw --dst /path/to/work_cpr --types CPR --format tiff --expect case=426,control=426

# 2. check LCC / RCC orientation, then write flipped copies (all breasts on the left)
python check_orientation.py --manifest /path/to/work_cpr/manifest.csv
python check_orientation.py --manifest /path/to/work_cpr/manifest.csv --apply --out /path/to/work_cpr_flipped

# 3. train ResNet50, VGG16, EfficientNet-B0 on 10%..60% of the data
python train.py --manifest /path/to/work_cpr_flipped/manifest.csv --out runs/cpr \
    --rotation 10 --translate 0.05 --repeats 3
```

The first run of `train.py` downloads the ImageNet weights from download.pytorch.org.
A GPU is used when found (CUDA, or Apple `mps`); CPU works but is slow for VGG16.

## What each step does

**prepare_data.py** scans the raw folder (sub-folders too) and reads the file names
(`C0393_CPR_LCC.png`, `N1038_VPR_RCC_box.tiff`, ...). It prints how many patients,
types, views and formats there are, writes `inventory.csv` with every file, and copies
the selection to `<dst>/case/` and `<dst>/control/` with a `manifest.csv`.
Options: `--types`, `--views`, `--format png|tiff`, `--with-boxes`, `--require-both-views`, `--dry-run`.

**check_orientation.py** finds which side the breast sits on in each image (bright
tissue in the left vs right half), reports it per view, lists images that disagree with
the rest or that it is unsure about, and with `--apply` mirrors images (and their box
files) so all breasts face `--target-side`, saved as TIFF (default) or PNG with `--save-format png`.

**train.py** for each model x fraction x repeat:
- picks a random fraction of *patients* (stratified case/control) for training, splits
  that into train/validation (`--val-ratio 0.2`), the rest is test
  (`--split-by image` to split images instead)
- loads ImageNet weights, freezes every layer, replaces the last layer with a new
  1-output layer and trains only that (Adam, class-weighted loss, early stopping on
  validation AUC)
- augments training images with random rotation (`--rotation` degrees) and translation
  (`--translate`, share of image size)
- writes `results.csv` (test AUC with 95% CI, sensitivity and specificity at 0.5 and at
  the Youden threshold chosen on validation), and per run `features_*.csv`: one row per
  image (train, val and test) with its label, split, predicted probability and the
  feature vector that feeds the last layer (2048 / 4096 / 1280 values)
- also saves the trained last-layer weights (`head_*.pt`) and the split (`splits_*.csv`)

Views: by default each run is done three ways, `--view-setups LCC+RCC,LCC,RCC`: both views pooled
in one model, LCC only, and RCC only. `results.csv` has a `views` column and file names start with
`LCC-RCC_`, `LCC_` or `RCC_`.

Other options: `--models`, `--fractions`, `--img-size 512` (or `H,W`),
`--epochs`, `--batch-size`, `--lr`, `--hflip`, `--no-pretrained` (only for testing).

## Guesses to confirm
- `C` = case (label 1), `N` = control (label 0).
- Train on CPR (confirmed). Meaning of DAT, PRO, VPR still open; DAT and PRO only have
  `_box.tiff` in the screenshots.
- Train on the `.tiff` images (confirmed); the `.png` files are probably masks.
- `_box.tiff` files are annotation boxes, not used for training by default.
- Splits are by patient so LCC and RCC of one person never sit in both train and test.
- TIFFs (CPR are 32-bit) are read with tifffile at full bit depth, NaN/inf replaced; images are min-max scaled one by one and resized to 512x512 (aspect ratio not kept).
- "Last layer weights for each sample" is read as the feature vector entering the last
  layer, which is per sample. The layer's own weights are saved separately.

## Tested
Run end to end on 80 synthetic images (40 fake patients) with random weights, since this
machine cannot download ImageNet weights. Real performance is untested.
