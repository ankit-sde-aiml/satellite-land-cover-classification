import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data import ROOT, DATA, CENTRAL, FEATURES, load

def analyze(df, output):
    output.mkdir(parents=True, exist_ok=True)
    counts = df.label.value_counts().sort_index()
    summary = {'rows':len(df), 'features':len(FEATURES), 'missing':int(df.isna().sum().sum()), 'duplicate_rows':int(df.duplicated().sum()), 'class_counts':{str(k):int(v) for k,v in counts.items()}}
    (output/'summary.json').write_text(json.dumps(summary, indent=2))
    df[FEATURES].describe().to_csv(output/'feature_statistics.csv')
    ax = counts.plot.bar(title='Training class distribution', ylabel='Samples', xlabel='Class ID')
    ax.figure.tight_layout(); ax.figure.savefig(output/'class_distribution.png', dpi=150); plt.close(ax.figure)
    axes = df[CENTRAL].hist(figsize=(8,6), bins=25)
    fig = axes.flat[0].figure; fig.tight_layout(); fig.savefig(output/'central_band_histograms.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,6)); im = ax.imshow(df[FEATURES].corr(), vmin=-1, vmax=1, cmap='coolwarm'); fig.colorbar(im, ax=ax); ax.set_title('Training spectral feature correlation'); fig.tight_layout(); fig.savefig(output/'correlation.png',dpi=150); plt.close(fig)

if __name__ == '__main__':
    analyze(load(DATA/'sat.trn',4435), ROOT/'reports')
