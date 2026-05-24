import numpy as np
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import io
import base64


def generate_heatmap(mri_slice: np.ndarray, mask_prob: np.ndarray) -> str:

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='black')

    fig.suptitle(
        'Stroke Lesion Analysis',
        color='white',
        fontsize=14,
        fontweight='bold',
        y=1.02
    )

    axes[0].imshow(mri_slice, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title('DWI Scan (Original)', color='white')
    axes[0].axis('off')

    axes[1].imshow(mri_slice, cmap='gray', vmin=0, vmax=1)

    hmap = axes[1].imshow(
        mask_prob,
        cmap='hot',
        alpha=0.55,
        vmin=0,
        vmax=1
    )

    axes[1].set_title('Lesion Probability Heatmap', color='white')
    axes[1].axis('off')

    plt.colorbar(hmap, ax=axes[1], fraction=0.046, pad=0.04)

    binary_mask = (mask_prob > 0.5).astype(float)

    axes[2].imshow(mri_slice, cmap='gray', vmin=0, vmax=1)

    axes[2].imshow(
        np.ma.masked_where(binary_mask == 0, binary_mask),
        cmap='Reds',
        alpha=0.6
    )

    axes[2].set_title('Lesion Segmentation Mask', color='white')
    axes[2].axis('off')

    plt.tight_layout()

    buf = io.BytesIO()

    plt.savefig(
        buf,
        format='png',
        dpi=120,
        bbox_inches='tight',
        facecolor='black'
    )


    plt.close(fig)

    buf.seek(0)

    return base64.b64encode(buf.read()).decode('utf-8')