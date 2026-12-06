"""LIC для полей прошлой курсовой (область [-3, 3]², те же параметры) — для сравнения со стрелками и линиями тока.
Запуск из корня репозитория:  python experiments/figures_course.py   ->  figures/fig_course_vortex.png, fig_course_superposition.png"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lic import make_field_course, make_noise, lic

os.makedirs("figures", exist_ok=True)
for name in ("uniform", "source", "sink", "vortex", "vortexsource", "dipole", "saddle", "superposition"):
    f = make_field_course(name)
    img = lic(f, make_noise(512, 512, seed=0), length_px=20, h_px=0.5)
    fig, ax = plt.subplots(figsize=(5.3, 5.3), dpi=100)
    cm = plt.get_cmap("gray").copy(); cm.set_bad("#d9534f")
    ax.imshow(np.ma.masked_invalid(img), cmap=cm, extent=(f.xmin, f.xmax, f.ymin, f.ymax), vmin=0.2, vmax=0.8)
    ax.set_title("LIC, L = 20 px"); fig.tight_layout()
    out = f"figures/fig_course_{name}.png"; fig.savefig(out); plt.close(fig); print("сохранено", out)
