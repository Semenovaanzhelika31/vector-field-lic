import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Визуализация векторных полей", layout="wide")
st.title("Научная визуализация векторных полей")
st.markdown("Интерактивное приложение для визуализации двумерных векторных полей")

st.sidebar.header("Параметры визуализации")

field_type = st.sidebar.selectbox(
    "Тип векторного поля",
    ["Источник (сток)", "Вихрь", "Вихреисточник", "Диполь", "Равномерный поток", "Седло (критическая точка)", "Суперпозиция: поток + источник + сток"]
)

view_mode = st.sidebar.radio("Режим отображения", ["Стрелки и линии тока", "LIC", "LIC + стрелки"])
is_arrows = view_mode == "Стрелки и линии тока"
is_lic = not is_arrows

# значения по умолчанию (нужны дальше по коду, даже если виджет скрыт)
grid_size = 25
show_grid = True
show_streamlines = True
arrow_scale = 0.5

if is_arrows:
    grid_size = st.sidebar.slider("Размер сетки для стрелок (N x N)", 10, 50, 25)
    show_grid = st.sidebar.checkbox("Показать сетку", True)
    show_streamlines = st.sidebar.checkbox("Показать линии тока", True)
else:
    lic_res = st.sidebar.selectbox("Разрешение LIC (px)", [128, 256, 512], index=2)
    lic_L = st.sidebar.slider("Длина свёртки L (px)", 5, 60, 20, 1)
    lic_h = st.sidebar.selectbox("Шаг интегрирования h (px)", [1.0, 0.5, 0.25], index=1)
    lic_kernel = st.sidebar.selectbox("Ядро свёртки", ["Прямоугольное (box)", "Треугольное", "Гауссово", "Ханна (косинус)"])
    lic_method = st.sidebar.selectbox("Метод интегрирования линии тока", ["RK2 (средняя точка)", "RK4"])
    if view_mode == "LIC + стрелки":
        grid_size = st.sidebar.slider("Число стрелок по стороне (N x N)", 10, 50, 25)

# Масштаб стрелок — только в режиме «Стрелки и линии тока»
if is_arrows:
    if field_type == "Диполь":
        st.sidebar.markdown(" *Для диполя: уменьшите масштаб (5-15), чтобы стрелки стали длиннее*")
        arrow_scale = st.sidebar.slider("Масштаб стрелок (чем меньше, тем длиннее)", 2, 30, 10, 1)
    elif field_type.startswith("Суперпозиция"):
        arrow_scale = st.sidebar.slider("Масштаб стрелок (чем меньше, тем длиннее)", 2, 40, 7, 1)
    elif field_type.startswith("Седло"):
        arrow_scale = st.sidebar.slider("Масштаб стрелок (чем меньше, тем длиннее)", 2, 40, 8, 1)
    else:
        arrow_scale = st.sidebar.slider("Множитель длины стрелок", 0.1, 2.0, 0.5, 0.05)

# Динамические параметры
Q = 1.0
Gamma = 1.0
M = 1.0

if field_type in ["Источник (сток)", "Вихреисточник"]:
    Q = st.sidebar.slider("Мощность источника Q (+ источник, - сток)", -2.0, 2.0, 1.0, 0.1)

if field_type in ["Вихрь", "Вихреисточник"]:
    Gamma = st.sidebar.slider("Циркуляция Γ", -2.0, 2.0, 1.0, 0.1)

if field_type == "Диполь":
    M = st.sidebar.slider("Момент диполя M", 0.5, 5.0, 1.0, 0.1)

if field_type == "Равномерный поток":
    flow_angle = st.sidebar.slider("Угол равномерного потока (градусы)", 0, 360, 0)
else:
    flow_angle = 0

# Параметр седла: u = k*x, v = -k*y
k = 1.0
if field_type.startswith("Седло"):
    k = st.sidebar.slider("Коэффициент деформации k", 0.2, 3.0, 1.0, 0.1)

# Параметры суперпозиции: равномерный поток вдоль оси x + источник в (-a, 0) + сток в (a, 0)
V0 = 0.5
a = 1.0
if field_type.startswith("Суперпозиция"):
    Q = st.sidebar.slider("Мощность источника и стока Q", 0.5, 10.0, 3.0, 0.1)
    V0 = st.sidebar.slider("Скорость равномерного потока V₀", 0.1, 2.0, 0.5, 0.1)
    a = st.sidebar.slider("Расстояние от начала координат до источника и стока a", 0.3, 2.0, 1.0, 0.1)

eps = 1e-6

# Координатная сетка для стрелок (quiver)
x = np.linspace(-3, 3, grid_size)
y = np.linspace(-3, 3, grid_size)
X, Y = np.meshgrid(x, y)

# Более мелкая сетка для линий тока (streamplot)
x_stream = np.linspace(-3, 3, 100)
y_stream = np.linspace(-3, 3, 100)
Xs, Ys = np.meshgrid(x_stream, y_stream)

# Расчёт полей
if field_type == "Вихрь":
    r2 = X**2 + Y**2 + eps
    U = -Gamma * Y / (2*np.pi * r2)
    V = Gamma * X / (2*np.pi * r2)
    title = f"Вихрь (Γ = {Gamma})"
    r2s = Xs**2 + Ys**2 + eps
    Us = -Gamma * Ys / (2*np.pi * r2s)
    Vs = Gamma * Xs / (2*np.pi * r2s)

elif field_type == "Источник (сток)":
    r2 = X**2 + Y**2 + eps
    U = Q * X / (2*np.pi * r2)
    V = Q * Y / (2*np.pi * r2)
    type_name = "Источник" if Q > 0 else "Сток"
    title = f"{type_name} (Q = {Q})"
    r2s = Xs**2 + Ys**2 + eps
    Us = Q * Xs / (2*np.pi * r2s)
    Vs = Q * Ys / (2*np.pi * r2s)

elif field_type == "Вихреисточник":
    r2 = X**2 + Y**2 + eps
    U = (Q * X - Gamma * Y) / (2*np.pi * r2)
    V = (Q * Y + Gamma * X) / (2*np.pi * r2)
    title = f"Вихреисточник (Q = {Q}, Γ = {Gamma})"
    r2s = Xs**2 + Ys**2 + eps
    Us = (Q * Xs - Gamma * Ys) / (2*np.pi * r2s)
    Vs = (Q * Ys + Gamma * Xs) / (2*np.pi * r2s)

elif field_type == "Диполь":
    r2 = X**2 + Y**2 + eps
    r4 = r2**2
    U = M * (Y**2 - X**2) / (2*np.pi * r4)
    V = M * (-2 * X * Y) / (2*np.pi * r4)
    title = f"Диполь (M = {M})"
    r2s = Xs**2 + Ys**2 + eps
    r4s = r2s**2
    Us = M * (Ys**2 - Xs**2) / (2*np.pi * r4s)
    Vs = M * (-2 * Xs * Ys) / (2*np.pi * r4s)

elif field_type.startswith("Седло"):
    # u = k*x, v = -k*y: в начале координат поле равно нулю (критическая точка), особенности нет
    U = k * X
    V = -k * Y
    title = f"Седло (k = {k}): u = kx, v = −ky"
    Us = k * Xs
    Vs = -k * Ys

elif field_type.startswith("Суперпозиция"):
    # источник в (-a, 0), сток в (a, 0), равномерный поток V0 вдоль оси x
    r1 = (X + a)**2 + Y**2 + eps
    r2 = (X - a)**2 + Y**2 + eps
    U = V0 + Q / (2*np.pi) * ((X + a) / r1 - (X - a) / r2)
    V = Q / (2*np.pi) * (Y / r1 - Y / r2)
    title = f"Суперпозиция: поток + источник + сток (Q = {Q}, V₀ = {V0}, a = {a})"
    r1s = (Xs + a)**2 + Ys**2 + eps
    r2s = (Xs - a)**2 + Ys**2 + eps
    Us = V0 + Q / (2*np.pi) * ((Xs + a) / r1s - (Xs - a) / r2s)
    Vs = Q / (2*np.pi) * (Ys / r1s - Ys / r2s)

else:  # Равномерный поток
    alpha_rad = np.radians(flow_angle)
    U = np.cos(alpha_rad) * np.ones_like(X)
    V = np.sin(alpha_rad) * np.ones_like(Y)
    title = f"Равномерный поток (угол = {flow_angle}°), V₀ = 1"
    Us = np.cos(alpha_rad) * np.ones_like(Xs)
    Vs = np.sin(alpha_rad) * np.ones_like(Ys)

magnitude = np.sqrt(U**2 + V**2)


# ========== LIC: ЛИНЕЙНАЯ ИНТЕГРАЛЬНАЯ СВЁРТКА ==========
LIC_R = 3.0          # область [-R, R]^2
LIC_NG = 401         # сетка поля для билинейной интерполяции
LIC_THR = 1e-6       # порог нулевого вектора
LIC_MASK = 0.06      # радиус маски вокруг особых точек


def lic_field(Xg, Yg, p):
    """Поле без регуляризации: в особых точках получатся inf/nan (они маскируются)."""
    ft, Qp, Gp, Mp, kp, V0p, ap, ang = p
    with np.errstate(all="ignore"):
        if ft == "Вихрь":
            r2 = Xg**2 + Yg**2
            return -Gp * Yg / (2*np.pi*r2), Gp * Xg / (2*np.pi*r2)
        if ft == "Источник (сток)":
            r2 = Xg**2 + Yg**2
            return Qp * Xg / (2*np.pi*r2), Qp * Yg / (2*np.pi*r2)
        if ft == "Вихреисточник":
            r2 = Xg**2 + Yg**2
            return (Qp*Xg - Gp*Yg) / (2*np.pi*r2), (Qp*Yg + Gp*Xg) / (2*np.pi*r2)
        if ft == "Диполь":
            r2 = Xg**2 + Yg**2
            r4 = r2**2
            return Mp*(Yg**2 - Xg**2) / (2*np.pi*r4), Mp*(-2*Xg*Yg) / (2*np.pi*r4)
        if ft.startswith("Седло"):
            return kp * Xg, -kp * Yg
        if ft.startswith("Суперпозиция"):
            r1 = (Xg + ap)**2 + Yg**2
            r2 = (Xg - ap)**2 + Yg**2
            return (V0p + Qp/(2*np.pi) * ((Xg + ap)/r1 - (Xg - ap)/r2),
                    Qp/(2*np.pi) * (Yg/r1 - Yg/r2))
        al = np.radians(ang)
        return np.cos(al) * np.ones_like(Xg), np.sin(al) * np.ones_like(Yg)


def lic_centers(ft, ap):
    if ft in ("Источник (сток)", "Вихрь", "Вихреисточник", "Диполь"):
        return [(0.0, 0.0)]
    if ft.startswith("Суперпозиция"):
        return [(-ap, 0.0), (ap, 0.0)]
    return []


def kernel_weight(name, t):
    """Вес ядра свёртки в точке на расстоянии t = |s|/L ∈ [0, 1] от центра."""
    if name.startswith("Треугольное"):
        return 1.0 - t
    if name.startswith("Гауссово"):
        return float(np.exp(-0.5*(t/0.4)**2))
    if name.startswith("Ханна"):
        return 0.5*(1.0 + np.cos(np.pi*t))
    return 1.0


@st.cache_data(show_spinner="Расчёт LIC...")
def compute_lic(p, NP, L, h, kernel="Прямоугольное (box)", method="RK2 (средняя точка)", seed=0):
    R, NG = LIC_R, LIC_NG
    g = np.linspace(-R, R, NG)
    GX, GY = np.meshgrid(g, g)
    GU, GV = lic_field(GX, GY, p)
    bad = ~np.isfinite(GU) | ~np.isfinite(GV)
    for cx, cy in lic_centers(p[0], p[6]):
        bad |= np.hypot(GX - cx, GY - cy) < LIC_MASK
    GU = np.where(bad, np.nan, GU)
    GV = np.where(bad, np.nan, GV)
    dg = 2*R/(NG - 1)

    def bilinear(A, x, y):
        fx = np.clip((x + R)/dg, 0, NG - 1.000001)
        fy = np.clip((y + R)/dg, 0, NG - 1.000001)
        i0 = fx.astype(int)
        j0 = fy.astype(int)
        tx = fx - i0
        ty = fy - j0
        return ((1-tx)*(1-ty)*A[j0, i0] + tx*(1-ty)*A[j0, i0+1]
                + (1-tx)*ty*A[j0+1, i0] + tx*ty*A[j0+1, i0+1])

    def unit(x, y):
        # сначала билинейная интерполяция компонент, потом нормировка вектора
        u = bilinear(GU, x, y)
        v = bilinear(GV, x, y)
        m = np.hypot(u, v)
        ok = np.isfinite(m) & (m > LIC_THR) & (np.abs(x) <= R) & (np.abs(y) <= R)
        with np.errstate(all="ignore"):
            return np.where(ok, u/m, 0.0), np.where(ok, v/m, 0.0), ok

    rng = np.random.default_rng(seed)
    T = rng.random((NP, NP))
    px = 2*R/NP
    xc = -R + (np.arange(NP) + 0.5)*px
    X0, Y0 = np.meshgrid(xc, xc)

    def noise(x, y):
        i = np.clip(((x + R)/px).astype(int), 0, NP - 1)
        j = np.clip(((y + R)/px).astype(int), 0, NP - 1)
        return T[j, i]

    _, _, ok0 = unit(X0, Y0)
    S = T.copy()
    Ncnt = np.ones((NP, NP))
    step = h*px
    n = int(L/h)
    use_rk4 = method.startswith("RK4")
    for sgn in (1, -1):
        x = X0.copy()
        y = Y0.copy()
        alive = ok0.copy()
        for j in range(1, n + 1):
            u1, v1, ok1 = unit(x, y)
            alive &= ok1
            if use_rk4:
                u2, v2, ok2 = unit(x + sgn*step/2*u1, y + sgn*step/2*v1)
                u3, v3, ok3_ = unit(x + sgn*step/2*u2, y + sgn*step/2*v2)
                u4, v4, ok4 = unit(x + sgn*step*u3, y + sgn*step*v3)
                alive &= ok2 & ok3_ & ok4
                du = (u1 + 2*u2 + 2*u3 + u4)/6
                dv = (v1 + 2*v2 + 2*v3 + v4)/6
            else:
                du, dv, ok2 = unit(x + sgn*step/2*u1, y + sgn*step/2*v1)   # RK2, метод средней точки
                alive &= ok2
            x = np.where(alive, x + sgn*step*du, x)
            y = np.where(alive, y + sgn*step*dv, y)
            _, _, ok5 = unit(x, y)
            alive &= ok5
            w = kernel_weight(kernel, j*h/L)
            S += np.where(alive, w*noise(x, y), 0.0)
            Ncnt += w*alive
    I = S / Ncnt          # нормировка по числу фактически использованных точек
    I[~ok0] = np.nan
    return I


if view_mode != "Стрелки и линии тока":
    if field_type == "Источник (сток)":
        st.info("Симметричный LIC не различает источник и сток: изображения совпадают. "
                "Направление потока показывают стрелки — используйте режим «LIC + стрелки».")
    lic_params = (field_type, Q, Gamma, M, k, V0, a, flow_angle)
    I = compute_lic(lic_params, lic_res, lic_L, lic_h, lic_kernel, lic_method)
    fig_lic, ax_lic = plt.subplots(figsize=(8, 8))
    bad = ~np.isfinite(I)
    n_px = I.shape[0]
    xs = np.linspace(-LIC_R, LIC_R, n_px)
    PX, PY = np.meshgrid(xs, xs)
    near_center = np.zeros_like(bad)
    centers = lic_centers(field_type, a)
    for cx, cy in centers:
        near_center |= np.hypot(PX - cx, PY - cy) <= LIC_MASK + 3 * (2 * LIC_R / n_px)
    I_show = np.where(bad, 0.5, I)
    ext = [-LIC_R, LIC_R, -LIC_R, LIC_R]
    ax_lic.imshow(I_show, cmap="gray", extent=ext, origin="lower", vmin=0.2, vmax=0.8, interpolation="bilinear")
    # центры — красные круги; прочие замаскированные области — красным без сглаживания
    from matplotlib.patches import Circle
    from matplotlib.colors import ListedColormap
    for cx, cy in centers:
        ax_lic.add_patch(Circle((cx, cy), LIC_MASK, color="#e0463c", zorder=3))
    other = bad & ~near_center
    if other.any():
        ax_lic.imshow(np.where(other, 1.0, np.nan), cmap=ListedColormap(["#e0463c"]), extent=ext,
                      origin="lower", interpolation="nearest", vmin=0, vmax=1)
    if view_mode == "LIC + стрелки":
        gx = np.linspace(-LIC_R, LIC_R, grid_size)
        GXa, GYa = np.meshgrid(gx, gx)
        Ua, Va = lic_field(GXa, GYa, lic_params)
        Ma = np.hypot(Ua, Va)
        with np.errstate(all="ignore"):
            Ua, Va = Ua/Ma, Va/Ma
        okm = np.isfinite(Ua) & np.isfinite(Va)
        for cx, cy in lic_centers(field_type, a):
            okm &= np.hypot(GXa - cx, GYa - cy) >= LIC_MASK
        ax_lic.quiver(GXa[okm], GYa[okm], Ua[okm], Va[okm], color="#1f77b4", alpha=0.8,
                      scale=grid_size*1.2, scale_units="width", width=0.003)
    ax_lic.set_title(f"LIC: {title}, L = {lic_L} px, {lic_kernel.split(' (')[0].lower()} ядро, {lic_method.split(' (')[0]}", fontsize=11)
    ax_lic.set_xlabel("x")
    ax_lic.set_ylabel("y")
    st.pyplot(fig_lic)
    import io
    _buf = io.BytesIO()
    fig_lic.savefig(_buf, format="png", dpi=200, bbox_inches="tight")
    st.download_button("⬇ Скачать изображение LIC (PNG)", data=_buf.getvalue(),
                       file_name="lic.png", mime="image/png")
    st.caption("Красный цвет — замаскированные особые точки и области, где линия тока не может быть построена.")


if view_mode == "Стрелки и линии тока":
    # ========== ФИГУРА ДЛЯ ОТОБРАЖЕНИЯ В STREAMLIT (нормальный размер) ==========
    fig_display, ax_display = plt.subplots(figsize=(10, 8))

    q_display = ax_display.quiver(X, Y, U, V, magnitude,
                                  scale=arrow_scale,
                                  scale_units='xy',
                                  cmap='viridis',
                                  alpha=0.8,
                                  width=0.005)

    plt.colorbar(q_display, ax=ax_display, label='Модуль скорости')

    if show_streamlines:
        ax_display.streamplot(Xs, Ys, Us, Vs,
                              color='red',
                              linewidth=0.8,
                              density=1.5,
                              arrowsize=0.8)

    ax_display.set_title(title, fontsize=14)
    ax_display.set_xlabel("x")
    ax_display.set_ylabel("y")
    if show_grid:
        ax_display.grid(True, linestyle='--', alpha=0.5)
    ax_display.axis("equal")
    ax_display.set_xlim(-3, 3)
    ax_display.set_ylim(-3, 3)

    # Отображаем в Streamlit
    st.pyplot(fig_display)

    # ========== ФУНКЦИЯ ДЛЯ СОХРАНЕНИЯ ВЫСОКОГО РАЗРЕШЕНИЯ (1920×1080, 300 dpi) ==========
    def save_high_res():
        fig_save, ax_save = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    
        q_save = ax_save.quiver(X, Y, U, V, magnitude,
                                scale=arrow_scale,
                                scale_units='xy',
                                cmap='viridis',
                                alpha=0.8,
                                width=0.005)
    
        plt.colorbar(q_save, ax=ax_save, label='Модуль скорости')
    
        if show_streamlines:
            ax_save.streamplot(Xs, Ys, Us, Vs,
                               color='red',
                               linewidth=0.8,
                               density=1.5,
                               arrowsize=0.8)
    
        ax_save.set_title(title, fontsize=14)
        ax_save.set_xlabel("x")
        ax_save.set_ylabel("y")
        if show_grid:
            ax_save.grid(True, linestyle='--', alpha=0.5)
        ax_save.axis("equal")
        ax_save.set_xlim(-3, 3)
        ax_save.set_ylim(-3, 3)
    
        fig_save.savefig("vector_field.png", dpi=300, bbox_inches='tight')
        plt.close(fig_save)
        st.success("Изображение сохранено как vector_field.png (1920×1080, 300 dpi)")

    if st.button(" Сохранить изображение как PNG (1920×1080, 300 dpi)"):
        save_high_res()

# ========== ИНФОРМАЦИОННЫЕ БЛОКИ ==========
with st.expander(" О текущем течении"):
    if field_type == "Источник (сток)":
        name = "Источник" if Q > 0 else "Сток"
        st.markdown(f"""
        **{name} (Q = {Q})**
        
        **Потенциал скорости и функция тока:**
        $$\\varphi(x,y)=\\frac{{Q}}{{2\\pi}}\\ln\\sqrt{{x^{2}+y^{2}}},\\quad \\psi(x,y)=\\frac{{Q}}{{2\\pi}}\\operatorname{{arctg}}\\frac{{y}}{{x}}$$
        
        **Компоненты скорости:**
        $$u_x = \\frac{{Q}}{{2\\pi}}\\frac{{x}}{{x^{2}+y^{2}}},\\quad u_y = \\frac{{Q}}{{2\\pi}}\\frac{{y}}{{x^{2}+y^{2}}}$$
        
        **Анализ.** Параметр $Q$ определяет мощность течения. При $Q>0$ линии тока расходятся от центра — это источник; при $Q<0$ линии тока сходятся к центру — это сток. Модуль скорости $|\\vec{{v}}| = |Q|/(2\\pi r)$ убывает как $1/r$. Линии тока — радиальные лучи.
        """)
    
    elif field_type == "Вихрь":
        st.markdown(f"""
        **Вихрь (Γ = {Gamma})**
        
        **Потенциал скорости и функция тока:**
        $$\\varphi(x,y)=\\frac{{\\Gamma}}{{2\\pi}}\\operatorname{{arctg}}\\frac{{y}}{{x}},\\quad \\psi(x,y)=-\\frac{{\\Gamma}}{{2\\pi}}\\ln\\sqrt{{x^{2}+y^{2}}}$$
        
        **Компоненты скорости:**
        $$u_x = -\\frac{{\\Gamma}}{{2\\pi}}\\frac{{y}}{{x^{2}+y^{2}}},\\quad u_y = \\frac{{\\Gamma}}{{2\\pi}}\\frac{{x}}{{x^{2}+y^{2}}}$$
        
        **Анализ.** Параметр $\\Gamma$ — циркуляция. При $\\Gamma>0$ вращение против часовой стрелки. Модуль скорости $|\\vec{{v}}| = |\\Gamma|/(2\\pi r)$ убывает как $1/r$. Линии тока — концентрические окружности.
        """)
    
    elif field_type == "Вихреисточник":
        st.markdown(f"""
        **Вихреисточник (Q = {Q}, Γ = {Gamma})**
        
        **Потенциал скорости и функция тока:**
        $$\\varphi(x,y)=\\frac{{Q}}{{2\\pi}}\\ln r + \\frac{{\\Gamma}}{{2\\pi}}\\theta,\\quad \\psi(x,y)=\\frac{{Q}}{{2\\pi}}\\theta - \\frac{{\\Gamma}}{{2\\pi}}\\ln r$$
        
        где $r = \\sqrt{{x^{2}+y^{2}}}$, $\\theta = \\operatorname{{arctg}}\\dfrac{{y}}{{x}}$.
        
        **Компоненты скорости:**
        $$u_x = \\frac{{Qx - \\Gamma y}}{{2\\pi(x^{2}+y^{2})}},\\quad u_y = \\frac{{Qy + \\Gamma x}}{{2\\pi(x^{2}+y^{2})}}$$
        
        **Анализ.** Вихреисточник — суперпозиция источника и вихря. Линии тока — логарифмические спирали. При $Q=0$ — вихрь, при $\\Gamma=0$ — источник.
        """)
    
    elif field_type == "Диполь":
        st.markdown(f"""
        **Диполь (ориентация по оси X, M = {M})**
        
        **Потенциал скорости и функция тока:**
        $$\\varphi(x,y)=\\frac{{M}}{{2\\pi}}\\frac{{x}}{{x^{2}+y^{2}}},\\quad \\psi(x,y)=-\\frac{{M}}{{2\\pi}}\\frac{{y}}{{x^{2}+y^{2}}}$$
        
        **Компоненты скорости:**
        $$u_x = \\frac{{M}}{{2\\pi}}\\frac{{y^{2} - x^{2}}}{{(x^{2}+y^{2})^{2}}},\\quad u_y = -\\frac{{M}}{{2\\pi}}\\frac{{2xy}}{{(x^{2}+y^{2})^{2}}}$$
        
        **Анализ.** Диполь возникает при сближении источника и стока равной интенсивности. Момент диполя $M$ задаётся пользователем. Модуль скорости $|\\vec{{v}}| \\sim M/r^{3}$. Линии тока — окружности, проходящие через начало координат, с центрами на оси $y$.
        """)
    
    elif field_type.startswith("Седло"):
        st.markdown(f"""
        **Седло (k = {k})**
        
        **Потенциал скорости и функция тока:**
        $$\\varphi(x,y)=\\frac{{k}}{{2}}\\left(x^{2}-y^{2}\\right),\\quad \\psi(x,y)=k\\,xy$$
        
        **Компоненты скорости:**
        $$u_x = kx,\\quad u_y = -ky$$
        
        **Анализ.** Течение вблизи критической точки (точки торможения): в начале координат скорость равна нулю, направление поля там не определено. Линии тока — гиперболы $xy=\\mathrm{{const}}$, оси координат — линии тока, разделяющие области течения. Модуль скорости $|\\vec{{v}}| = k r$ растёт линейно, особенностей поле не имеет.
        """)

    elif field_type.startswith("Суперпозиция"):
        st.markdown(f"""
        **Суперпозиция: равномерный поток, источник и сток (Q = {Q}, V₀ = {V0}, a = {a})**
        
        **Компоненты скорости** (источник в $(-a,0)$, сток в $(a,0)$):
        $$u_x = V_0 + \\frac{{Q}}{{2\\pi}}\\left[\\frac{{x+a}}{{(x+a)^{2}+y^{2}}} - \\frac{{x-a}}{{(x-a)^{2}+y^{2}}}\\right],\\quad u_y = \\frac{{Q}}{{2\\pi}}\\left[\\frac{{y}}{{(x+a)^{2}+y^{2}}} - \\frac{{y}}{{(x-a)^{2}+y^{2}}}\\right]$$
        
        **Анализ.** Поля складываются, так как течение потенциальное. Линии тока выходят из источника, входят в сток и обтекают их; часть линий замыкается между источником и стоком. Чем больше $Q$ и $a$ и чем меньше $V_0$, тем больше область замкнутых линий тока.
        """)

    else:  # Равномерный поток
        st.markdown(f"""
        **Равномерный поток (угол = {flow_angle}°)**
        
        **Потенциал скорости и функция тока:**
        $$\\varphi(x,y)= V_0(x\\cos\\alpha_0 + y\\sin\\alpha_0),\\quad \\psi(x,y)= V_0(y\\cos\\alpha_0 - x\\sin\\alpha_0)$$
        
        **Компоненты скорости:**
        $$u_x = V_0\\cos\\alpha_0,\\quad u_y = V_0\\sin\\alpha_0$$
        
        **Анализ.** При $\\alpha_0 = 0$ поток направлен вдоль оси $x$; при $\\alpha_0 = 90^\\circ$ — вдоль оси $y$. Линии тока — параллельные прямые.
        """)

with st.expander(" О приложении"):
    st.markdown(r"""
    **Реализованные типы полей:**
    - **Источник (сток)** – радиальное течение
    - **Вихрь** – круговое течение  
    - **Вихреисточник** – спирали
    - **Диполь** – замкнутые линии тока
    - **Равномерный поток** – параллельные линии
    - **Седло** – критическая точка, гиперболические линии тока
    - **Суперпозиция** – поток + источник + сток
    
    **Режим LIC** — линейная интегральная свёртка: белый шум усредняется вдоль линии тока (схема Рунге–Кутты 2-го порядка, билинейная интерполяция, прямоугольное ядро, нормировка по числу использованных точек, маска особых точек).
    
    **Технологии:** Python, NumPy, Matplotlib, Streamlit.
    
    **Особенности реализации:**
    - Для стрелок (`quiver`) используется сетка до 50×50 точек (читаемость)
    - Для линий тока (`streamplot`) — сетка 100×100 точек (плавность)
    - Добавлена константа ε = 10⁻⁶ для избежания деления на ноль в особых точках
    """)
