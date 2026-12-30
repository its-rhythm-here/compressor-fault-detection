# Air compressor fault detection

[This notebook](code.ipynb) classifies compressor signals into eight operating conditions. It extracts 70 features from each recording, selects 25 using mutual information and trains a support vector machine with a radial basis function kernel.

**Status** · Completed EE656 team project at IIT Kanpur.

## Which faults looked alike?

The saved run classified **356 of 360** test signals correctly. Three LOV signals were classified as Riderbelt and one Piston signal as Flywheel. Each row of the matrix represents 45 examples of the true condition.

> [!IMPORTANT]
> The notebook fits the scaler and selects features using all 1,800 examples before splitting the data. Test labels therefore influence feature selection. Both the 98.89% test accuracy and 97.50% mean five-fold accuracy are provisional. A fresh evaluation should fit both steps inside each training fold.

![Confusion matrix for eight compressor conditions. Three LOV signals were predicted as Riderbelt and one Piston signal as Flywheel.](docs/confusion-matrix.png)

## Signal features

| Transform | Values | What the notebook keeps |
| --- | ---: | --- |
| Fourier transform | 8 | Mean magnitudes of the first eight groups of ten bins |
| Discrete cosine transform | 40 | First 40 orthonormal coefficients |
| Haar wavelet packets | 8 | Mean absolute coefficients at level three |
| Short-time Fourier transform | 10 | Time-averaged magnitudes of the first ten bins |
| Time domain | 4 | Mean, standard deviation, kurtosis and skewness |

The classifier uses `C=100` and `gamma=0.01`. The stratified split assigns 1,440 examples to training and 360 to testing.

## Run in Google Colab

1. Open `code.ipynb` in a fresh Colab runtime. The notebook uses Python, NumPy, SciPy, PyWavelets, scikit-learn, Matplotlib and seaborn.
2. Upload your authorised copy of `Air_dataset.zip` to `/content/`. It is excluded from this repository. Check the archive layout below before running the first cell.
3. Run the extraction cell once in an empty workspace. It moves the class folders up one level and recursively removes the extracted `/content/dataset/Air_dataset/` directory. Keep unrelated files out of that path.
4. Check the directory listing, then run the remaining cells in order. The classification report, fold scores and confusion matrix appear inline. The notebook does not export a trained model.

<details>
<summary>Archive layout and input checks</summary>

```text
Air_dataset.zip
└── Air_dataset/
    ├── Bearing/
    ├── Flywheel/
    ├── Healthy/
    ├── LIV/
    ├── LOV/
    ├── NRV/
    ├── Piston/
    └── Riderbelt/
```

Each folder contains `.dat` files. The loader reads only the first line of each file as comma-separated numbers. The FFT step needs at least 80 bins in the first half of the spectrum and a bin count divisible by ten.

If dependencies are missing, run this in a separate Colab cell before importing them.

```python
%pip install numpy scipy PyWavelets scikit-learn matplotlib seaborn
```

</details>

## Repository layout

| File | Contents |
| --- | --- |
| [code.ipynb](code.ipynb) | Data loading, feature extraction, SVM training and evaluation |
| `docs/confusion-matrix.png` | Test confusion matrix from the saved run |
