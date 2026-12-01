# -*- coding: utf-8 -*-
"""
Лабораторна робота №9 з курсу "Методи та технології обчислень".
Метод Хука-Дживса багатовимірної оптимізації (метод нульового порядку)
і його застосування до розв'язку системи нелінійних рівнянь.

Система (власний вибір, у методичці її немає):
    f1(x, y) = x^2 + y^2 - 4 = 0,
    f2(x, y) = e^x + y - 1   = 0.
Цільова функція  Phi(x, y) = f1^2 + f2^2.

Як і в попередніх роботах, увесь чисельний рахунок написано вручну на списках
Python і модулі math: ні numpy, ні scipy; matplotlib — лише для малювання.
"""

import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
PLOTS = os.path.join(HERE, "plots")

# Параметри методу для системи (п. 4 ходу роботи)
Q = 2.0             # коефіцієнт зменшення кроку: dx_i := dx_i / q
P = 2.0             # коефіцієнт пошуку по зразку: Xp = X1 + p (X1 - X0)
EPS1 = 1e-6         # ||dX|| < eps1  і мінімальний крок по координаті
EPS2 = 1e-12        # |Phi(X1) - Phi(X0)| < eps2
DX0 = 0.5           # початковий крок, однаковий для всіх змінних
GRID_READ = 0.5     # крок сітки, з якою «зчитуємо» наближення з графіка
MAX_EVAL = 2_000_000


# ------------------------------------------------------------ система рівнянь


def f1(x, y):
    """Коло радіуса 2: x^2 + y^2 - 4."""
    return x * x + y * y - 4.0


def f2(x, y):
    """Експонента: e^x + y - 1 (тобто крива y = 1 - e^x)."""
    return math.exp(x) + y - 1.0


def phi(X):
    """Цільова функція Phi = f1^2 + f2^2 >= 0; дорівнює нулю лише в розв'язку."""
    a = f1(X[0], X[1])
    b = f2(X[0], X[1])
    return a * a + b * b


# ------------------------------------------------------- тестові функції (с.3)


def rosenbrock(X):
    x1, x2 = X
    return 100.0 * (x1 * x1 - x2) ** 2 + (x1 - 1.0) ** 2


def power_fn(X):
    x1, x2 = X
    return (10.0 * (x1 - x2) ** 2 + (x1 - 1.0) ** 2) ** 4


def root_fn(X):
    x1, x2 = X
    return (10.0 * (x1 - x2) ** 2 + (x1 - 1.0) ** 2) ** 0.25


def wood(X):
    x1, x2, x3, x4 = X
    return (100.0 * (x2 - x1 * x1) ** 2 + (1.0 - x1) ** 2
            + 90.0 * (x4 - x3 * x3) ** 2 + (1.0 - x3) ** 2
            + 10.1 * ((x2 - 1.0) ** 2 + (x4 - 1.0) ** 2)
            + 19.8 * (x2 - 1.0) * (x4 - 1.0))


def powell(X):
    x1, x2, x3, x4 = X
    return ((x1 + 10.0 * x2) ** 2 + 5.0 * (x3 - x4) ** 2
            + 10.0 * (x1 - x4) ** 4 + (x2 - 2.0 * x3) ** 4)


def miele(X):
    x1, x2, x3, x4 = X
    return ((math.exp(x1) - x2) ** 4 + 100.0 * (x2 - x3) ** 6
            + math.tan(x3 - x4) ** 4 + x1 ** 8 + (x4 - 1.0) ** 2)


# назва, функція, X(0) з методички, відомий мінімум
TESTS = [
    ("Розенброка", rosenbrock, [-1.2, 0.0], [1.0, 1.0]),
    ("Степенева", power_fn, [-1.2, 0.0], [1.0, 1.0]),
    ("Коренева", root_fn, [-1.2, 0.0], [1.0, 1.0]),
    ("Вуда", wood, [-3.0, -1.0, -3.0, -1.0], [1.0, 1.0, 1.0, 1.0]),
    ("Пауелла", powell, [-3.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]),
    ("Мієле", miele, [1.0, 2.0, 2.0, 2.0], [0.0, 1.0, 1.0, 1.0]),
]


# ------------------------------------------------------------ допоміжне


class Counted:
    """Обгортка, що рахує кожне обчислення цільової функції."""

    def __init__(self, f):
        self.f = f
        self.n = 0

    def __call__(self, X):
        self.n += 1
        return self.f(X)


def norm(v):
    return math.sqrt(sum(t * t for t in v))


def dist(a, b):
    return norm([a[i] - b[i] for i in range(len(a))])


# ------------------------------------------------------ метод Хука-Дживса


def explore(F, base, f_base, steps, q, eps1, reduce=True, compare="current"):
    """Досліджуючий пошук (пп. 3-4 методички).

    Для кожної координати i пробуємо x_i = base_i + dx_i, потім base_i - dx_i.
    Якщо жоден напрям не зменшив Phi — ділимо крок dx_i на q і пробуємо цю
    координату ще раз; коли dx_i < eps1, лишаємо x_i = base_i і йдемо далі.
    При reduce=False (п. 8, пошук із точки Xp) кроки не зменшуються.

    compare="current": порівнюємо з Phi поточної точки (з уже прийнятими
    зсувами попередніх координат) — класичний Хук-Дживс;
    compare="base": буквально з Phi(X(0)), як записано в методичці.
    Список steps змінюється на місці — зменшені кроки переходять далі.
    """
    X = base[:]
    fX = f_base
    for i in range(len(base)):
        while True:
            moved = False
            for sign in (1.0, -1.0):
                trial = X[:]
                trial[i] = base[i] + sign * steps[i]
                ft = F(trial)
                if ft < (fX if compare == "current" else f_base):
                    X, fX, moved = trial, ft, True
                    break
            if moved or not reduce:
                break
            steps[i] /= q
            if steps[i] < eps1:
                break               # x_i(1) = x_i(0), переходимо до i + 1
    return X, fX


def hooke_jeeves(f, x0, dx, q=Q, p=P, eps1=EPS1, eps2=EPS2,
                 compare="current", reset_steps=False, max_eval=MAX_EVAL):
    """Метод Хука-Дживса за пп. 1-9 методички.

    Повертає словник: точка мінімуму, значення, траєкторія базисних точок
    (з типом кроку: 'Д' — досліджуючий пошук, 'З' — пошук по зразку),
    лічильники ітерацій і обчислень функції, причина зупинки.
    """
    F = Counted(f)
    steps = [float(dx)] * len(x0) if not isinstance(dx, list) else dx[:]
    X0 = list(x0)
    F0 = F(X0)
    traj = [(X0[:], F0, "0")]
    n_expl = n_pat = n_pat_ok = 0
    stop = ""
    while True:
        # пп. 3-4: досліджуючий пошук навколо базисної точки X0
        X1, F1 = explore(F, X0, F0, steps, q, eps1, True, compare)
        n_expl += 1
        # п. 5
        if X1 == X0:
            stop = "X(1) = X(0)"
            break
        traj.append((X1[:], F1, "Д"))
        if norm(steps) < eps1 and abs(F1 - F0) < eps2:
            X0, F0 = X1, F1
            stop = "||dX|| < eps1 і |dPhi| < eps2"
            break
        # пп. 6-9: пошук по зразку, поки він дає виграш
        while True:
            Xp = [X1[i] + p * (X1[i] - X0[i]) for i in range(len(X1))]
            Fp = F(Xp)
            X2, F2 = explore(F, Xp, Fp, steps, q, eps1, False, compare)
            n_pat += 1
            if F2 < F1:                      # п. 9, умова виконується
                X0, F0, X1, F1 = X1, F1, X2, F2
                traj.append((X1[:], F1, "З"))
                n_pat_ok += 1
                if F.n > max_eval:
                    break
            else:                            # п. 9, умова не виконується
                X0, F0 = X1, F1
                break
        if reset_steps:
            steps = [float(dx)] * len(x0) if not isinstance(dx, list) else dx[:]
        if F.n > max_eval:
            stop = "ліміт обчислень"
            break
    return dict(x=X0, f=F0, traj=traj, steps=len(traj) - 1, n_expl=n_expl,
                n_pat=n_pat, n_pat_ok=n_pat_ok, n_eval=F.n, stop=stop,
                final_steps=steps)


# ------------------------------------------------- еталон: метод Ньютона 2x2


def newton_2x2(x, y, tol=1e-15, maxit=50):
    """Метод Ньютона для системи f1 = f2 = 0, розв'язок 2x2 за Крамером.

    J = [[2x, 2y], [e^x, 1]],  J * d = F,  (x, y) := (x, y) - d.
    """
    for k in range(1, maxit + 1):
        a, b = f1(x, y), f2(x, y)
        ex = math.exp(x)
        det = 2.0 * x - 2.0 * y * ex
        dx = (a - 2.0 * y * b) / det
        dy = (2.0 * x * b - ex * a) / det
        x, y = x - dx, y - dy
        if abs(dx) + abs(dy) < tol:
            return [x, y], k
    return [x, y], maxit


# --------------------------------------------- п.1: графіки та наближення


def curve_intersections(a=-3.0, b=3.0, n=6000):
    """Точки перетину кола з кривою y = 1 - e^x, як їх видно на графіку.

    Підставляємо y = 1 - e^x у рівняння кола: g(x) = x^2 + (1 - e^x)^2 - 4,
    шукаємо зміни знака g на дрібній сітці і уточнюємо лінійно — це рівно
    те, що робить око на графіку, лише з числами.
    """
    g = lambda t: t * t + (1.0 - math.exp(t)) ** 2 - 4.0
    pts = []
    h = (b - a) / n
    for k in range(n):
        u, v = a + k * h, a + (k + 1) * h
        gu, gv = g(u), g(v)
        if gu == 0.0 or gu * gv < 0.0:
            t = u - gu * (v - u) / (gv - gu)
            pts.append([t, 1.0 - math.exp(t)])
    return pts


def read_off(pt, cell=GRID_READ):
    """Початкове наближення, «зчитане» з графіка: найближчий вузол сітки."""
    return [round(c / cell) * cell for c in pt]


# ------------------------------------------------------------------ сітка Phi


def grid_values(f, xs, ys):
    """Значення функції на сітці (рядки — y, стовпці — x) — на списках."""
    return [[f([x, y]) for x in xs] for y in ys]


def linspace(a, b, n):
    return [a + (b - a) * k / (n - 1) for k in range(n)]


# ------------------------------------------------------------------ виведення


def write_trajectory(path, res, label, x0, dx):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Траєкторія спуску методом Хука-Дживса, %s\n" % label)
        fh.write("# X(0) = (%g, %g), dX = (%g, %g), q = %g, p = %g, "
                 "eps1 = %g, eps2 = %g\n" % (x0[0], x0[1], dx, dx, Q, P, EPS1, EPS2))
        fh.write("# тип: 0 — початкова точка, Д — досліджуючий пошук, "
                 "З — пошук по зразку\n")
        fh.write("%5s %4s %22s %22s %14s\n" % ("k", "тип", "x", "y", "Phi"))
        for k, (X, fX, kind) in enumerate(res["traj"]):
            fh.write("%5d %4s %22.15f %22.15f %14.6e\n" % (k, kind, X[0], X[1], fX))
        fh.write("# Кроків: %d, досліджуючих пошуків: %d, пошуків по зразку: %d "
                 "(успішних %d), обчислень Phi: %d\n"
                 % (res["steps"], res["n_expl"], res["n_pat"], res["n_pat_ok"],
                    res["n_eval"]))
        fh.write("# Зупинка: %s\n" % res["stop"])


def write_tests(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Тест методу Хука-Дживса на функціях методички\n")
        for r in rows:
            fh.write("%-11s X* = (%s)\n" % (r["name"], ", ".join("%.8f" % v for v in r["x"])))
            fh.write("%11s f = %.4e, кроків %d, обчислень f %d, |X - X_min| = %.3e,"
                     " зупинка: %s\n" % ("", r["f"], r["steps"], r["n_eval"],
                                         r["err"], r["stop"]))


# -------------------------------------------------------------------- графіки


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_curves(sols, guesses):
    plt = _plt()
    ts = linspace(0.0, 2.0 * math.pi, 400)
    xs = linspace(-3.0, 2.2, 400)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    ax.plot([2 * math.cos(t) for t in ts], [2 * math.sin(t) for t in ts],
            color="#1f77b4", lw=1.8, label="f1 = 0:  x² + y² = 4")
    ax.plot(xs, [1 - math.exp(x) for x in xs], color="#d62728", lw=1.8,
            label="f2 = 0:  y = 1 − eˣ")
    for k, (s, g) in enumerate(zip(sols, guesses), 1):
        ax.plot(*s, "o", ms=7, mfc="white", mec="#222222", mew=1.4, zorder=5)
        ax.plot(*g, "s", ms=7, color="#2ca02c", zorder=6)
        ax.annotate("X(0)_%d = (%.1f; %.1f)" % (k, g[0], g[1]), g,
                    textcoords="offset points", xytext=(8, 8 if k == 1 else -16),
                    fontsize=9, color="#2ca02c")
    ax.plot([], [], "o", mfc="white", mec="#222222", label="перетин кривих")
    ax.plot([], [], "s", color="#2ca02c", label="початкове наближення (сітка 0.5)")
    ax.set_xticks([v * 0.5 for v in range(-6, 5)])
    ax.set_yticks([v * 0.5 for v in range(-6, 6)])
    ax.set_xlim(-3, 2.2)
    ax.set_ylim(-3, 2.6)
    ax.set_aspect("equal")
    ax.axhline(0, color="#555555", lw=0.6)
    ax.axvline(0, color="#555555", lw=0.6)
    ax.grid(alpha=0.35)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Графіки рівнянь системи")
    ax.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "curves.png"), dpi=120)
    plt.close(fig)


def plot_trajectory(res, sol, name, title, box):
    """Траєкторія поверх ліній рівня Phi; значення сітки рахуємо самі."""
    plt = _plt()
    x_a, x_b, y_a, y_b = box
    xs = linspace(x_a, x_b, 161)
    ys = linspace(y_a, y_b, 161)
    Z = grid_values(phi, xs, ys)
    Zlog = [[math.log10(v + 1e-16) for v in row] for row in Z]
    lo = math.floor(min(min(r) for r in Zlog))
    hi = math.ceil(max(max(r) for r in Zlog))
    levels = [lo + k * 0.5 for k in range(int((hi - lo) / 0.5) + 1)]
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    cs = ax.contour(xs, ys, Zlog, levels=levels, cmap="viridis", linewidths=0.9)
    cb = fig.colorbar(cs, ax=ax)
    cb.set_label("lg Φ")
    px = [t[0][0] for t in res["traj"]]
    py = [t[0][1] for t in res["traj"]]
    ax.plot(px, py, "-", color="#d62728", lw=1.3, zorder=4)
    for (X, _, kind) in res["traj"]:
        ax.plot(X[0], X[1], "o" if kind != "З" else "^", ms=4.5 if kind != "З" else 6,
                color="#d62728" if kind != "З" else "#ff7f0e", zorder=5)
    ax.plot(px[0], py[0], "s", ms=8, color="#2ca02c", zorder=6, label="X(0)")
    ax.plot(*sol, "*", ms=14, color="black", zorder=7, label="розв'язок (Ньютон)")
    ax.plot([], [], "o", color="#d62728", ms=4.5, label="крок досліджуючого пошуку")
    ax.plot([], [], "^", color="#ff7f0e", ms=6, label="прийнятий пошук по зразку")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, name), dpi=120)
    plt.close(fig)


def plot_convergence(runs, sols):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    colors = ["#1f77b4", "#d62728"]
    for k, (res, sol) in enumerate(zip(runs, sols)):
        e = [max(dist(X, sol), 1e-17) for X, _, _ in res["traj"]]
        ph = [max(fX, 1e-30) for _, fX, _ in res["traj"]]
        ax.semilogy(range(len(e)), e, "o-", ms=3, lw=1.4, color=colors[k],
                    label="розв'язок %d: ||X(k) − X*||" % (k + 1))
        ax.semilogy(range(len(ph)), ph, "--", lw=1.2, color=colors[k], alpha=0.7,
                    label="розв'язок %d: Φ(X(k))" % (k + 1))
    ax.axhline(EPS1, color="#555555", ls=":", lw=1.2, label="ε1 = %g" % EPS1)
    ax.axhline(EPS2, color="#999999", ls="-.", lw=1.2, label="ε2 = %g" % EPS2)
    ax.set_xlabel("номер кроку на траєкторії k")
    ax.set_ylabel("похибка, Φ")
    ax.set_title("Збіжність методу Хука-Дживса для обох розв'язків")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "convergence.png"), dpi=120)
    plt.close(fig)


def plot_rosenbrock(res):
    plt = _plt()
    xs = linspace(-1.6, 1.4, 181)
    ys = linspace(-0.6, 1.6, 141)
    Z = grid_values(rosenbrock, xs, ys)
    Zlog = [[math.log10(v + 1e-12) for v in row] for row in Z]
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    cs = ax.contour(xs, ys, Zlog, levels=[k * 0.5 for k in range(-6, 7)],
                    cmap="viridis", linewidths=0.8)
    fig.colorbar(cs, ax=ax).set_label("lg f")
    ax.plot([t[0][0] for t in res["traj"]], [t[0][1] for t in res["traj"]],
            ".-", color="#d62728", lw=0.8, ms=3)
    ax.plot(-1.2, 0.0, "s", color="#2ca02c", ms=8, label="X(0) = (−1.2; 0)")
    ax.plot(1, 1, "*", color="black", ms=14, label="мінімум (1; 1)")
    ax.plot(xs, [x * x for x in xs], ":", color="#555555", lw=1,
            label="дно яру x2 = x1²")
    ax.set_xlim(-1.6, 1.4)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Функція Розенброка: траєкторія Хука-Дживса (%d кроків)"
                 % res["steps"])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "rosenbrock.png"), dpi=120)
    plt.close(fig)


def plot_q_sweep(rows):
    plt = _plt()
    qs = [r[0] for r in rows]
    fig, ax1 = plt.subplots(figsize=(8.5, 4.4))
    ax1.plot(qs, [r[2] for r in rows], "o-", color="#1f77b4", lw=1.8,
             label="обчислень Φ (розв'язок 1)")
    ax1.plot(qs, [r[5] for r in rows], "s-", color="#d62728", lw=1.8,
             label="обчислень Φ (розв'язок 2)")
    ax1.set_xscale("log")
    ax1.set_xticks(qs)
    ax1.set_xticklabels(["%g" % v for v in qs])
    ax1.set_xlabel("коефіцієнт зменшення кроку q")
    ax1.set_ylabel("кількість обчислень Φ")
    ax1.set_title("Вартість розв'язку залежно від q (ε1 = %g, ΔX = %g)"
                  % (EPS1, DX0))
    ax1.grid(alpha=0.3, which="both")
    ax1.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "q_sweep.png"), dpi=120)
    plt.close(fig)


# -------------------------------------------------------------------- головна


def first_within(res, sol, tol):
    """Перший номер кроку, на якому ||X(k) - X*|| < tol (або None)."""
    for k, (X, _, _) in enumerate(res["traj"]):
        if dist(X, sol) < tol:
            return k
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(PLOTS, exist_ok=True)

    # ------------------------------------------- п.1 графіки і наближення
    cross = curve_intersections()
    guesses = [read_off(c) for c in cross]
    print("Перетин кривих (з графіка):  %s"
          % "; ".join("(%.3f, %.3f)" % tuple(c) for c in cross))
    print("Початкові наближення (сітка %.1f): %s"
          % (GRID_READ, "; ".join("(%.1f, %.1f)" % tuple(g) for g in guesses)))

    # -------------------------------------------------- п.3 тестові функції
    tests = []
    for name, f, x0, xmin in TESTS:
        res = hooke_jeeves(f, x0, DX0)
        res.update(name=name, x0=x0, xmin=xmin, err=dist(res["x"], xmin))
        tests.append(res)
        print("%-11s f = %.3e  кроків %5d  обчислень %7d  |X-Xmin| = %.2e  [%s]"
              % (name, res["f"], res["steps"], res["n_eval"], res["err"], res["stop"]))
    write_tests(os.path.join(OUT, "tests.txt"), tests)
    print("Тести              -> out/tests.txt")

    # ------------------------------------------------ п.4 розв'язок системи
    sols, newton_its, runs = [], [], []
    for k, g in enumerate(guesses, 1):
        ref, its = newton_2x2(g[0], g[1])
        res = hooke_jeeves(phi, g, DX0)
        sols.append(ref)
        newton_its.append(its)
        runs.append(res)
        X = res["x"]
        print("Розв'язок %d: X* = (%.10f, %.10f), Phi = %.3e" % (k, X[0], X[1], res["f"]))
        print("   f1 = %+.3e, f2 = %+.3e" % (f1(*X), f2(*X)))
        print("   Ньютон (%d іт.): (%.15f, %.15f), |X - X_N| = %.3e"
              % (its, ref[0], ref[1], dist(X, ref)))
        print("   кроків %d (досл. %d, зразок %d/%d), обчислень Phi %d, зупинка: %s"
              % (res["steps"], res["n_expl"], res["n_pat_ok"], res["n_pat"],
                 res["n_eval"], res["stop"]))

    # ----------------------------------------------- п.5 траєкторії у файл
    for k, (res, g) in enumerate(zip(runs, guesses), 1):
        write_trajectory(os.path.join(OUT, "trajectory_%d.txt" % k), res,
                         "розв'язок %d" % k, g, DX0)
    print("Траєкторії         -> out/trajectory_1.txt, out/trajectory_2.txt")
    reach = [first_within(res, s, EPS1) for res, s in zip(runs, sols)]
    print("Перший крок з ||X - X*|| < eps1: %s" % ", ".join(map(str, reach)))

    # кількість кроків для різної заданої точності
    eps_rows = []
    for e in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]:
        row = [e]
        for g, s in zip(guesses, sols):
            r = hooke_jeeves(phi, g, DX0, eps1=e, eps2=e * e)
            row += [r["steps"], r["n_eval"], dist(r["x"], s)]
        eps_rows.append(row)
        print("eps1 = %.0e: кроків %3d / %3d, обчислень %4d / %4d, похибка %.1e / %.1e"
              % (e, row[1], row[4], row[2], row[5], row[3], row[6]))

    # ------------------------------------------ спостереження: q, dX, p, варіанти
    q_rows = []
    for q in [1.5, 2.0, 3.0, 5.0, 10.0, 20.0]:
        row = [q]
        for g, s in zip(guesses, sols):
            r = hooke_jeeves(phi, g, DX0, q=q)
            row += [r["steps"], r["n_eval"], dist(r["x"], s)]
        q_rows.append(row)
        print("q = %4g: кроків %3d / %3d, обчислень %4d / %4d, похибка %.1e / %.1e"
              % (q, row[1], row[4], row[2], row[5], row[3], row[6]))
    dx_rows = []
    for d in [0.01, 0.1, 0.5, 1.0, 2.0]:
        row = [d]
        for g, s in zip(guesses, sols):
            r = hooke_jeeves(phi, g, d)
            row += [r["steps"], r["n_eval"], dist(r["x"], s)]
        dx_rows.append(row)
        print("dX = %4g: кроків %3d / %3d, обчислень %4d / %4d, похибка %.1e / %.1e"
              % (d, row[1], row[4], row[2], row[5], row[3], row[6]))
    var_rows = []
    variants = [("p = 2, порівняння з поточною (основний)", {}),
                ("p = 1 (класичний крок 2X1 − X0)", dict(p=1.0)),
                ("порівняння з Φ(X(0)) буквально", dict(compare="base")),
                ("скидання ΔX після невдалого зразка", dict(reset_steps=True))]
    for label, kw in variants:
        row = [label]
        for g, s in zip(guesses, sols):
            r = hooke_jeeves(phi, g, DX0, **kw)
            row += [r["steps"], r["n_eval"], dist(r["x"], s)]
        rr = hooke_jeeves(rosenbrock, [-1.2, 0.0], DX0, **kw)
        row += [rr["n_eval"], dist(rr["x"], [1.0, 1.0])]
        var_rows.append(row)
        print("%-42s обчислень %4d / %4d, Розенброк %6d (похибка %.1e)"
              % (label, row[2], row[5], row[7], row[8]))

    # ----------------------------------------------------------- графіки
    plot_curves(cross, guesses)
    for k, (res, s) in enumerate(zip(runs, sols), 1):
        xs = [t[0][0] for t in res["traj"]] + [s[0]]
        ys = [t[0][1] for t in res["traj"]] + [s[1]]
        m = 0.25
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + m
        plot_trajectory(res, s, "trajectory_%d.png" % k,
                        "Траєкторія спуску до розв'язку %d (%d кроків)"
                        % (k, res["steps"]),
                        (cx - half, cx + half, cy - half, cy + half))
    plot_convergence(runs, sols)
    plot_rosenbrock(tests[0])
    plot_q_sweep(q_rows)
    print("Графіки            -> plots/curves.png, trajectory_1.png, trajectory_2.png,")
    print("                      convergence.png, rosenbrock.png, q_sweep.png")

    return dict(cross=cross, guesses=guesses, tests=tests, sols=sols,
                newton_its=newton_its, runs=runs, reach=reach, eps_rows=eps_rows,
                q_rows=q_rows, dx_rows=dx_rows, var_rows=var_rows)


if __name__ == "__main__":
    main()
