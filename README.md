# Neural Style Transfer (AdaIN)

A Flask web app that repaints a photo in the style of another image, using Adaptive Instance Normalization (AdaIN) in PyTorch.

**Live demo:** https://neural-style-transfer-2oe8.onrender.com/

## Features

- Upload a content image and a style image
- Adjust style strength with a slider (0 to 1)
- Preview and download the result

## Examples

| Content | Style | Output |
|---|---|---|
| <img src="examples/brad_pitt.jpg" width="200"> | <img src="examples/sketch.png" width="200"> | <img src="examples/stylized_brad_pitt.jpg" width="200"> |
| <img src="examples/brad_pitt.jpg" width="200"> | <img src="examples/picasso_seated_nude_hr.jpg" width="200"> | <img src="examples/stylized1_brad_pitt.jpg" width="200"> |

## How It Works

1. A pretrained VGG encoder extracts features from both images.
2. AdaIN matches the mean and standard deviation of the content features to those of the style features.
3. A decoder, trained in this project, turns those features back into an image.

## Tech Stack

Python, PyTorch, torchvision, Flask, Bootstrap

## Run Locally

Requires Python 3.12 or later.

```bash
git clone https://github.com/heydhruvharish/Neural-style-transfer.git
cd Neural-style-transfer
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install torch torchvision
python app.py
```

Then open http://localhost:5000.

Images are resized to at most 256 px on the longer side to save memory.

## Training

Place your images in `ContentData/` and `StyleData/`, then run:

```bash
python train.py --experiment my_run --batch_size 16 --epochs 200 --style_weight 10 --save_interval 20
```

Checkpoints and sample outputs are saved in `experiment/my_run/`. The app loads its weights from `experiment/final_exp/decoder_final.pth`.

## Project Structure

```
├── app.py              # Flask app
├── train.py            # Decoder training
├── utils/              # Models, AdaIN and dataset helpers
├── templates/          # Web interface
├── examples/           # Sample images
├── experiment/         # Trained weights and training samples
└── vgg_normalised.pth  # Pretrained encoder weights
```

## Reference

Huang and Belongie, [Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization](https://arxiv.org/abs/1703.06868), ICCV 2017.

## Author

[Dhruv Harish](https://github.com/heydhruvharish)
