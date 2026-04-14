# Putting This on GitHub

Step-by-step to publish the code repository (the viewer is launched locally — not hosted online).

## 1. Create the Repository

1. Go to https://github.com → click "+" → "New repository"
2. Name: `automated-crc-segmentation`
3. Choose Public or Private
4. Don't initialize with README, .gitignore, or LICENSE (the repo has these)
5. Click "Create repository"

## 2. Push the Code

Open terminal in the project folder:

```bash
cd automated-crc-segmentation

git init
git branch -M main
git add .
git commit -m "Initial commit"
git remote add origin https://github.com/YOUR_USERNAME/automated-crc-segmentation.git
git push -u origin main
```

When prompted for password, use a personal access token from https://github.com/settings/tokens (select "repo" scope).

## 3. Future Updates

```bash
git add .
git commit -m "Description of changes"
git push
```

## What's Included vs Excluded

The `.gitignore` automatically excludes:
- Training data (`data/`)
- Model files (`models/*.pkl`)
- WSI files (`*.svs`)
- DeepZoom output (`output/`, `deepzoom/`)
- Class maps (`*.npy`)

This keeps the repo small. Users clone the code, then generate their own outputs.

## Why Not Host the Viewer Online

The viewer is designed to run locally for these reasons:

1. **DeepZoom outputs are large** (2-4 GB per WSI), exceeding free hosting limits
2. **WSI data is often sensitive** (patient data, unpublished research)
3. **Local launch is simple** — one Python command starts the viewer
4. **No internet required** once running

Anyone who clones the repo can train the model and view their own WSIs locally.
