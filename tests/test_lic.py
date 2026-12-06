"""Автотесты базового LIC. Запуск из корня проекта: python -m pytest tests"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lic import make_field, make_noise, lic, lic_reference, pixel_centers


def test_vectorized_matches_reference():
    f = make_field("superposition", n=201)
    noise = make_noise(40, 40, seed=1)
    a = lic(f, noise, length_px=6, h_px=0.5)
    b = lic_reference(f, noise, length_px=6, h_px=0.5)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    m = ~np.isnan(a)
    assert np.max(np.abs(a[m] - b[m])) < 1e-12


def test_source_and_sink_give_same_image():
    noise = make_noise(128, 128, seed=0)
    a = lic(make_field("source"), noise, length_px=15)
    b = lic(make_field("sink"), noise, length_px=15)
    m = ~np.isnan(a)
    assert np.max(np.abs(a[m] - b[m])) < 1e-9


def test_uniform_flow_is_anisotropic():
    W = 192
    img = lic(make_field("uniform", angle_deg=30.0), make_noise(W, W), length_px=20)
    gy, gx = np.gradient(img)
    a = math.radians(30.0)
    along = np.abs(gx * math.cos(a) - gy * math.sin(a))[25:-25, 25:-25].mean()
    across = np.abs(gx * math.sin(a) + gy * math.cos(a))[25:-25, 25:-25].mean()
    assert along / across < 0.6


def test_singularity_is_masked():
    W = 128
    f = make_field("vortex", r_mask=0.06)
    img = lic(f, make_noise(W, W), length_px=10)
    X, Y = pixel_centers(f, W, W)
    r = np.hypot(X, Y)
    assert np.isnan(img[r < 0.04]).all()          # центр замаскирован
    assert not np.isnan(img[r > 0.2]).any()        # вне маски значения есть


def test_values_stay_in_texture_range():
    W = 96
    noise = make_noise(W, W)
    img = lic(make_field("vortexsource"), noise, length_px=10)
    m = ~np.isnan(img)
    assert img[m].min() >= noise.min() - 1e-12 and img[m].max() <= noise.max() + 1e-12


def test_rk2_keeps_vortex_streamline_on_circle():
    f = make_field("vortex", n=801)
    h = 1.0 * 2.0 / 512
    x = np.array([0.5]); y = np.array([0.0])
    u1, v1, _ = f.direction(x, y)
    for _ in range(40):
        u2, v2, _ = f.direction(x + 0.5 * h * u1, y + 0.5 * h * v1)
        x = x + h * u2; y = y + h * v2
        u1, v1, _ = f.direction(x, y)
    assert abs(np.hypot(x, y)[0] - 0.5) < 1e-5


# --------------------------------------------------------------------------
# Ядра, RK4, блочная обработка и точность интегратора на точном поле
# --------------------------------------------------------------------------
def _vortex_exact_drift(h_px, integrator, R=0.5, path_px=40.0, W=512):
    """Дрейф радиуса при интегрировании по ТОЧНОЙ формуле вихря (без сетки и интерполяции)."""
    def d(x, y):
        r = math.hypot(x, y)
        return -y / r, x / r
    h = h_px * 2.0 / W
    x, y = R, 0.0
    for _ in range(int(round(path_px / h_px))):
        u1, v1 = d(x, y)
        if integrator == "rk2":
            u, v = d(x + 0.5 * h * u1, y + 0.5 * h * v1)
        else:
            u2, v2 = d(x + 0.5 * h * u1, y + 0.5 * h * v1)
            u3, v3 = d(x + 0.5 * h * u2, y + 0.5 * h * v2)
            u4, v4 = d(x + h * u3, y + h * v3)
            u = (u1 + 2 * u2 + 2 * u3 + u4) / 6.0
            v = (v1 + 2 * v2 + 2 * v3 + v4) / 6.0
        x += h * u; y += h * v
    return abs(math.hypot(x, y) - R)


def test_kernels_match_reference():
    f = make_field("superposition", n=201)
    noise = make_noise(32, 32, seed=2)
    for kernel in ("triangle", "gauss"):
        a = lic(f, noise, length_px=6, h_px=0.5, kernel=kernel)
        b = lic_reference(f, noise, length_px=6, h_px=0.5, kernel=kernel)
        assert np.array_equal(np.isnan(a), np.isnan(b))
        m = ~np.isnan(a)
        assert np.max(np.abs(a[m] - b[m])) < 1e-12


def test_rk4_matches_reference():
    f = make_field("vortexsource", n=201)
    noise = make_noise(32, 32, seed=3)
    a = lic(f, noise, length_px=6, h_px=1.0, integrator="rk4")
    b = lic_reference(f, noise, length_px=6, h_px=1.0, integrator="rk4")
    assert np.array_equal(np.isnan(a), np.isnan(b))
    m = ~np.isnan(a)
    assert np.max(np.abs(a[m] - b[m])) < 1e-12


def test_result_does_not_depend_on_chunk_size():
    f = make_field("superposition")
    noise = make_noise(96, 96, seed=4)
    a = lic(f, noise, length_px=8)
    b = lic(f, noise, length_px=8, chunk=1000)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    m = ~np.isnan(a)
    assert np.max(np.abs(a[m] - b[m])) == 0.0


def test_unknown_kernel_or_integrator_raises():
    f = make_field("uniform")
    noise = make_noise(16, 16)
    for kw in ({"kernel": "sinc"}, {"integrator": "euler"}):
        try:
            lic(f, noise, length_px=4, **kw)
        except ValueError:
            continue
        raise AssertionError("ожидалось ValueError")


def test_rk2_exact_vortex_drift_is_third_order():
    # на фиксированном пути ошибка RK2 убывает как h^3: при h -> h/2 в 8 раз
    d2 = _vortex_exact_drift(2.0, "rk2")
    d1 = _vortex_exact_drift(1.0, "rk2")
    assert 7.0 < d2 / d1 < 9.0


def test_rk4_is_more_accurate_than_rk2_on_exact_vortex():
    assert _vortex_exact_drift(2.0, "rk4") < 1e-3 * _vortex_exact_drift(2.0, "rk2")


def test_course_superposition_stagnation_point():
    """Поля прошлой курсовой: точка торможения суперпозиции на оси x при x² = a² + Q·a/(π·V0)."""
    import math
    from lic import make_field_course
    f = make_field_course("superposition", n=1201)
    x_th = math.sqrt(1.5 ** 2 + 8.2 * 1.5 / (math.pi * 1.2))      # ≈ 2.35
    xs = np.linspace(2.0, 2.8, 400)
    u, v, ok = f.direction(xs, np.zeros_like(xs))
    assert ok.all()
    # справа от стока знак u меняется с «−» на «+» в точке торможения
    i = np.where(np.diff(np.sign(u)) != 0)[0]
    assert len(i) == 1 and abs(xs[i[0]] - x_th) < 0.01


def test_course_fields_have_expected_domain():
    from lic import make_field_course
    for name in ("uniform", "source", "sink", "vortex", "vortexsource", "dipole", "saddle", "superposition"):
        f = make_field_course(name, n=201)
        assert (f.xmin, f.xmax, f.ymin, f.ymax) == (-3.0, 3.0, -3.0, 3.0)
