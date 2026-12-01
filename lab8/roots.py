# -*- coding: utf-8 -*-
"""
Лабораторна робота №8 з курсу "Методи та технології обчислень".
Чисельні методи розв'язування нелінійних рівнянь з одним невідомим.

Трансцендентна функція (власний вибір — методичка її не задає):
    F(x) = cos x - 0.2 x  на [-5; 5], h = 0.1.
Алгебраїчне рівняння третього порядку (власний вибір):
    x^3 - 2x^2 + 3x - 5 = 0.

Як і в попередніх роботах, увесь чисельний рахунок написано вручну на
звичайних числах Python і модулі math: ні numpy, ні scipy. Для вимірювання
порядку збіжності ті самі функції методів проганяються ще раз у 100-значній
десятковій арифметиці (стандартний модуль decimal), cos і sin для неї
пораховано власними рядами Тейлора. matplotlib задіяно лише для малювання.
"""

import math
import os
from decimal import Decimal, localcontext

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
PLOTS = os.path.join(HERE, "plots")

A, B, H = -5.0, 5.0, 0.1        # відрізок і крок табуляції
EPS = 1e-10                     # задана точність
POLY = [-5.0, 3.0, -2.0, 1.0]   # a0..a3:  x^3 - 2x^2 + 3x - 5
HP_PREC = 100                   # знаків у високоточному прогоні
HP_EPS = Decimal("1e-70")       # точність високоточного прогону


# ------------------------------------------------------------------ функція


def F(x):
    return math.cos(x) - 0.2 * x


def dF(x):
    return -math.sin(x) - 0.2


def d2F(x):
    return -math.cos(x)


def d3F(x):
    return math.sin(x)


# ---------------------------------------- та сама функція у 100 знаках


def dec_cos(x):
    """cos x рядом Тейлора у десятковій арифметиці поточної точності."""
    tiny = Decimal(10) ** (-(HP_PREC + 5))
    term, s, k, x2 = Decimal(1), Decimal(1), 0, x * x
    while abs(term) > tiny:
        k += 2
        term = -term * x2 / (k * (k - 1))
        s += term
    return s


def dec_sin(x):
    tiny = Decimal(10) ** (-(HP_PREC + 5))
    term, s, k, x2 = x, x, 1, x * x
    while abs(term) > tiny:
        k += 2
        term = -term * x2 / (k * (k - 1))
        s += term
    return s


C02 = Decimal("0.2")


def F_hp(x):
    return dec_cos(x) - C02 * x


def dF_hp(x):
    return -dec_sin(x) - C02


def d2F_hp(x):
    return -dec_cos(x)


# --------------------------------------------------------- п.1 табуляція


def tabulate(f, a, b, h, path):
    """Табуляція f на [a, b] з кроком h у текстовий файл."""
    n = int(round((b - a) / h))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# F(x) = cos x - 0.2x на [%g; %g], h = %g\n" % (a, b, h))
        fh.write("%4s %8s %22s\n" % ("i", "x_i", "y_i = F(x_i)"))
        for i in range(n + 1):
            x = round(a + i * h, 12)
            fh.write("%4d %8.2f %22.15e\n" % (i, x, f(x)))
    return n + 1


def read_table(path):
    """Зчитування вузлів {x_i, y_i} з файлу табуляції."""
    xs, ys = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if parts[0] == "i":
                continue
            xs.append(float(parts[1]))
            ys.append(float(parts[2]))
    return xs, ys


def sign_changes(xs, ys):
    """Відрізки [x_i, x_i+1], на кінцях яких F має різні знаки.
    Повертає (x_i, x_i+1, 'зростає' / 'спадає')."""
    res = []
    for i in range(len(xs) - 1):
        if ys[i] * ys[i + 1] < 0:
            kind = "зростає" if ys[i + 1] > ys[i] else "спадає"
            res.append((xs[i], xs[i + 1], kind))
    return res


# ------------------------------------------------------- п.2 методи
# Кожен метод повертає (x, кількість ітерацій, історія наближень, збігся?).
# Критерій зупинки (п.3): |F(x_n+1)| < eps  і  |x_n+1 - x_n| < eps.


def _sqrt(v):
    return v.sqrt() if isinstance(v, Decimal) else math.sqrt(v)


def _bad(x):
    return x != x or abs(x) > 1e6


def simple_iteration(F, x0, tau, eps=EPS, maxit=2000):
    """Метод простої релаксації: x_n+1 = x_n + tau * F(x_n)."""
    xs, x, fx = [x0], x0, F(x0)
    for n in range(1, maxit + 1):
        x_new = x + tau * fx
        xs.append(x_new)
        if _bad(x_new):
            return x_new, n, xs, False
        f_new = F(x_new)
        if abs(f_new) < eps and abs(x_new - x) < eps:
            return x_new, n, xs, True
        x, fx = x_new, f_new
    return x, maxit, xs, False


def newton(F, dF, x0, eps=EPS, maxit=200):
    """Метод Ньютона: x_n+1 = x_n - F(x_n) / F'(x_n)."""
    xs, x, fx = [x0], x0, F(x0)
    for n in range(1, maxit + 1):
        x_new = x - fx / dF(x)
        xs.append(x_new)
        f_new = F(x_new)
        if abs(f_new) < eps and abs(x_new - x) < eps:
            return x_new, n, xs, True
        x, fx = x_new, f_new
    return x, maxit, xs, False


def chebyshev(F, dF, d2F, x0, eps=EPS, maxit=200):
    """Метод Чебишева: x_n+1 = x_n - F/F' - 1/2 * F^2 F'' / F'^3."""
    xs, x, fx = [x0], x0, F(x0)
    for n in range(1, maxit + 1):
        d1, d2 = dF(x), d2F(x)
        x_new = x - fx / d1 - fx * fx * d2 / (2 * d1 ** 3)
        xs.append(x_new)
        f_new = F(x_new)
        if abs(f_new) < eps and abs(x_new - x) < eps:
            return x_new, n, xs, True
        x, fx = x_new, f_new
    return x, maxit, xs, False


def chords(F, x0, x1, eps=EPS, maxit=200):
    """Метод хорд (січних): x_n+1 = x_n - F(x_n)(x_n - x_n-1)/(F(x_n) - F(x_n-1))."""
    xs, f0, f1 = [x0, x1], F(x0), F(x1)
    for n in range(1, maxit + 1):
        if f1 == f0:
            return x1, n - 1, xs, abs(f1) < eps
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        xs.append(x2)
        f2 = F(x2)
        if abs(f2) < eps and abs(x2 - x1) < eps:
            return x2, n, xs, True
        x0, f0, x1, f1 = x1, f1, x2, f2
    return x1, maxit, xs, False


def parabolas(F, x0, x1, x2, eps=EPS, maxit=200):
    """Метод парабол (Мюллера) за формулою методички.

    Позначення: x2 = x_n, x1 = x_n-1, x0 = x_n-2. Квадратне рівняння
    F2*D^2 + Bq*D + F(x_n) = 0 відносно D = x_n+1 - x_n, де
    Bq = (x_n - x_n-1) F(x_n,x_n-1,x_n-2) + F(x_n,x_n-1); беремо менший за
    модулем корінь.
    """
    xs = [x0, x1, x2]
    f0, f1, f2 = F(x0), F(x1), F(x2)
    for n in range(1, maxit + 1):
        f12 = (f2 - f1) / (x2 - x1)                 # F(x_n, x_n-1)
        f01 = (f1 - f0) / (x1 - x0)                 # F(x_n-1, x_n-2)
        f012 = (f12 - f01) / (x2 - x0)              # F(x_n, x_n-1, x_n-2)
        Bq = (x2 - x1) * f012 + f12
        if f012 == 0:
            delta = -f2 / Bq
        else:
            disc = Bq * Bq - 4 * f012 * f2
            root = _sqrt(disc) if disc > 0 else 0 * disc
            d1 = (-Bq + root) / (2 * f012)
            d2 = (-Bq - root) / (2 * f012)
            delta = d1 if abs(d1) < abs(d2) else d2
        x3 = x2 + delta
        xs.append(x3)
        f3 = F(x3)
        if abs(f3) < eps and abs(x3 - x2) < eps:
            return x3, n, xs, True
        if f3 == f2:
            return x3, n, xs, abs(f3) < eps
        x0, f0, x1, f1, x2, f2 = x1, f1, x2, f2, x3, f3
    return x2, maxit, xs, False


def inverse_interp2(F, x0, x1, eps=EPS, maxit=200):
    """Зворотна інтерполяція за двома вузлами: x_n+1 = L1(0)."""
    xs, y0, y1 = [x0, x1], F(x0), F(x1)
    for n in range(1, maxit + 1):
        if y1 == y0:
            return x1, n - 1, xs, abs(y1) < eps
        x2 = -y1 / (y0 - y1) * x0 - y0 / (y1 - y0) * x1
        xs.append(x2)
        y2 = F(x2)
        if abs(y2) < eps and abs(x2 - x1) < eps:
            return x2, n, xs, True
        x0, y0, x1, y1 = x1, y1, x2, y2
    return x1, maxit, xs, False


def inverse_interp3(F, x0, x1, x2, eps=EPS, maxit=200):
    """Зворотна інтерполяція за трьома вузлами: x_n+1 = L2(0),
    x0 = x_n-2, x1 = x_n-1, x2 = x_n, y_k = F(x_k)."""
    xs, y0, y1, y2 = [x0, x1, x2], F(x0), F(x1), F(x2)
    for n in range(1, maxit + 1):
        if y0 == y1 or y1 == y2 or y0 == y2:
            return x2, n - 1, xs, abs(y2) < eps
        x3 = (y1 * y2 / ((y0 - y1) * (y0 - y2)) * x0
              + y0 * y2 / ((y1 - y0) * (y1 - y2)) * x1
              + y0 * y1 / ((y2 - y0) * (y2 - y1)) * x2)
        xs.append(x3)
        y3 = F(x3)
        if abs(y3) < eps and abs(x3 - x2) < eps:
            return x3, n, xs, True
        x0, y0, x1, y1, x2, y2 = x1, y1, x2, y2, x3, y3
    return x2, maxit, xs, False


def aitken(F, x0, tau, eps=EPS, maxit=200):
    """Проста релаксація з прискоренням Ейткена (схема з методички):
    x1 = f(x0), x2 = f(x1), x3 = x2 + (x2 - x1)^2 / (2 x1 - x2 - x0), ...
    Повертає кількість циклів; у кожному циклі два обчислення F."""
    xs, x, fx = [x0], x0, F(x0)
    for n in range(1, maxit + 1):
        x1 = x + tau * fx
        x2 = x1 + tau * F(x1)
        den = 2 * x1 - x2 - x
        x3 = x2 + (x2 - x1) ** 2 / den if den != 0 else x2
        xs += [x1, x2, x3]
        f3 = F(x3)
        if abs(f3) < eps and abs(x3 - x2) < eps:
            return x3, n, xs, True
        x, fx = x3, f3
    return x, maxit, xs, False


# ----------------------------------------------- оцінка порядку збіжності


def errors(xs, ref):
    return [abs(x - ref) for x in xs]


def order_estimates(e, floor):
    """p_n = ln(e_n+1 / e_n) / ln(e_n / e_n-1) для трійок, де всі e > floor."""
    p = []
    for k in range(1, len(e) - 1):
        if e[k + 1] > floor and e[k] > floor and e[k - 1] > floor \
                and e[k] != e[k - 1]:
            p.append(float((e[k + 1] / e[k]).ln() / (e[k] / e[k - 1]).ln())
                     if isinstance(e[k], Decimal)
                     else math.log(e[k + 1] / e[k]) / math.log(e[k] / e[k - 1]))
    return p


# --------------------------------------- п.5-8 алгебраїчне рівняння


def write_poly(path, a):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Коефіцієнти алгебраїчного рівняння a0 + a1 x + ... + am x^m = 0\n")
        fh.write("# m = %d; далі a0, a1, ..., am\n" % (len(a) - 1))
        fh.write("%d\n" % (len(a) - 1))
        fh.write(" ".join("%g" % v for v in a) + "\n")


def read_poly(path):
    """Зчитування коефіцієнтів многочлена з файлу у масив a[0..m]."""
    with open(path, encoding="utf-8") as fh:
        rows = [l.split() for l in fh if l.strip() and not l.startswith("#")]
    m = int(rows[0][0])
    a = [float(v) for v in rows[1]]
    if len(a) != m + 1:
        raise ValueError("у файлі %d коефіцієнтів, а степінь %d" % (len(a), m))
    return a


def horner(a, x):
    """Значення многочлена a0 + a1 x + ... + am x^m за схемою Горнера."""
    value = 0 * x
    for coef in reversed(a):
        value = value * x + coef
    return value


def newton_horner(a, x0, eps=EPS, maxit=200):
    """Метод Ньютона за схемою Горнера: F(x_n) = b0, F'(x_n) = c1.

    b_m = a_m,  b_i = a_i + x_n b_i+1;   c_m = b_m,  c_i = b_i + x_n c_i+1.
    Повертає також коефіцієнти b для останнього x — частку від ділення
    на (x - x*), тобто многочлен-«залишок» степеня m-1.
    """
    m = len(a) - 1
    xs, x = [x0], x0
    for n in range(1, maxit + 1):
        b = [0.0] * (m + 1)
        c = [0.0] * (m + 1)
        b[m] = c[m] = a[m]
        for i in range(m - 1, -1, -1):
            b[i] = a[i] + x * b[i + 1]
        for i in range(m - 1, 0, -1):
            c[i] = b[i] + x * c[i + 1]
        x_new = x - b[0] / c[1]
        xs.append(x_new)
        if abs(horner(a, x_new)) < eps and abs(x_new - x) < eps:
            b_fin = [0.0] * (m + 1)
            b_fin[m] = a[m]
            for i in range(m - 1, -1, -1):
                b_fin[i] = a[i] + x_new * b_fin[i + 1]
            return x_new, n, xs, True, b_fin
        x = x_new
    return x, maxit, xs, False, None


def lin(a, alpha0, beta0, eps=EPS, maxit=1000):
    """Метод Ліна для пари комплексних коренів alpha +- i beta.

    p = -2 alpha, q = alpha^2 + beta^2. Ділимо многочлен на x^2 + p x + q:
    a_m = b_m, a_m-1 = b_m-1 + p b_m, a_i = b_i + p b_i+1 + q b_i+2;
    з умови нульового лінійного залишку
    q1 = a0 / b2,  p1 = (a1 b2 - a0 b3) / b2^2.
    Повертає (alpha, beta, ітерацій, історія [(alpha, beta, p, q)], статус).
    """
    m = len(a) - 1
    p, q = -2 * alpha0, alpha0 ** 2 + beta0 ** 2
    hist = [(alpha0, beta0, p, q)]
    for n in range(1, maxit + 1):
        b = [0.0] * (m + 2)
        b[m] = a[m]
        b[m - 1] = a[m - 1] - p * b[m]
        for i in range(m - 2, 1, -1):
            b[i] = a[i] - p * b[i + 1] - q * b[i + 2]
        if b[2] == 0:
            return None, None, n, hist, "b2 = 0: ділення на нуль"
        q1 = a[0] / b[2]
        p1 = (a[1] * b[2] - a[0] * b[3]) / b[2] ** 2
        alpha1 = -p1 / 2
        if q1 - alpha1 ** 2 <= 0:
            return None, None, n, hist, "q1 - alpha1^2 <= 0: дійсна пара"
        beta1 = math.sqrt(q1 - alpha1 ** 2)
        hist.append((alpha1, beta1, p1, q1))
        if abs(alpha1 - alpha0) <= eps and abs(beta1 - beta0) <= eps:
            return alpha1, beta1, n, hist, "збігся"
        if abs(p1) > 1e8:
            return None, None, n, hist, "розбіжність"
        alpha0, beta0, p, q = alpha1, beta1, p1, q1
    return alpha0, beta0, maxit, hist, "не збігся за %d ітерацій" % maxit


# ------------------------------------------------------------------ графіки


def draw_plots(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dpi = 120
    colors = {"Проста ітерація": "#7f7f7f", "Ньютон": "#1f77b4",
              "Чебишев": "#d62728", "Хорди": "#2ca02c", "Параболи": "#9467bd",
              "Зворотна інтерп. (2 вузли)": "#bcbd22",
              "Зворотна інтерп. (3 вузли)": "#ff7f0e",
              "Ейткен (тау грубе)": "#17becf", "Проста іт. (тау грубе)": "#8c564b"}

    # --- 1. функція і корені
    xs = [A + (B - A) * k / 800 for k in range(801)]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(xs, [F(x) for x in xs], color="#1f77b4", lw=1.8,
            label="F(x) = cos x - 0.2x")
    ax.plot(R["tab_x"], R["tab_y"], ".", ms=3, color="#555555",
            label="вузли табуляції, h = 0.1")
    ax.axhline(0, color="#333333", lw=0.8)
    for x in R["all_roots"]:
        ax.plot([x], [0], "o", ms=6, mfc="white", mec="#888888")
    for key, col in (("A", "#2ca02c"), ("B", "#d62728")):
        rt = R["roots"][key]
        ax.plot([rt["ref"]], [0], "o", ms=8, color=col,
                label="x*_%s = %.6f (%s)" % (key, rt["ref"], rt["kind"]))
    ax.set_xlabel("x")
    ax.set_ylabel("F(x)")
    ax.set_title("Табуляція F(x) на [-5; 5] і вибрані корені")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "function.png"), dpi=dpi)
    plt.close(fig)

    # --- 2. збіжність методів для кожного кореня
    for key in ("A", "B"):
        rt = R["roots"][key]
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for name, res in rt["runs"].items():
            e = [max(v, 1e-17) for v in errors(res["xs"], rt["ref"])]
            ax.semilogy(range(len(e)), e, "o-", ms=3.5, lw=1.4,
                        color=colors.get(name), label=name)
        ax.axhline(EPS, color="#333333", ls="--", lw=1,
                   label="eps = 1e-10")
        ax.set_xlabel("номер наближення n (з урахуванням початкових)")
        ax.set_ylabel("|x_n - x*|")
        ax.set_title("Збіжність методів до кореня x*_%s = %.6f"
                     % (key, rt["ref"]))
        ax.set_xlim(-0.5, 16.5)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS, "conv_%s.png" % key), dpi=dpi)
        plt.close(fig)

    # --- 3. ln e_n+1 проти ln e_n у 100-значному прогоні (нахил = порядок)
    fig, ax = plt.subplots(figsize=(9, 5))
    rt = R["roots"]["A"]
    for name, hp in rt["hp"].items():
        e = [float(v) for v in hp["e"] if v > 0]
        e = [v for v in e if v > 1e-90]
        if len(e) > 2:
            ax.loglog(e[:-1], e[1:], "o-", ms=3.5, lw=1.3,
                      color=colors.get(name), label="%s, p = %.3f"
                      % (name, hp["p"]))
    ax.set_xlabel("|x_n - x*|")
    ax.set_ylabel("|x_n+1 - x*|")
    ax.set_title("Порядок збіжності: нахил у логарифмічному масштабі "
                 "(корінь A, 100 знаків)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "order.png"), dpi=dpi)
    plt.close(fig)

    # --- 4. залежність кількості ітерацій від tau
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key in zip(axs, ("A", "B")):
        rt = R["roots"][key]
        sw = rt["sweep"]
        cap = R["sweep_cap"]
        good = [s for s in sw if s[2]]
        bad = [s for s in sw if not s[2] and not s[3]]
        oth = [s for s in sw if s[3]]
        ax.plot([s[0] for s in good], [s[1] for s in good], ".", ms=3,
                color="#1f77b4", label="збіглося до x*")
        if bad:
            ax.plot([s[0] for s in bad], [cap] * len(bad), "x", ms=3,
                    color="#d62728", label="не збіглося")
        if oth:
            ax.plot([s[0] for s in oth], [s[1] for s in oth], ".", ms=3,
                    color="#ff7f0e", label="збіглося до іншого кореня")
        lo, hi = sorted((0.0, -2.0 / rt["dF"]))
        ax.axvspan(lo, hi, color="#2ca02c", alpha=0.08,
                   label="-2 < tau F'(x*) < 0")
        ax.axvline(-1.0 / rt["dF"], color="#d62728", ls="--", lw=1,
                   label="tau = -1/F'(x*)")
        ax.set_yscale("log")
        ax.set_ylim(1, cap * 1.6)
        ax.set_xlabel("tau")
        ax.set_ylabel("ітерацій до eps = 1e-10")
        ax.set_title("Корінь %s (x* = %.3f)" % (key, rt["ref"]))
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, loc="upper center")
    fig.suptitle("Проста релаксація: кількість ітерацій від tau "
                 "(%d = не збіглося)" % R["sweep_cap"], fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "tau_sweep.png"), dpi=dpi)
    plt.close(fig)

    # --- 5. кубічний многочлен і метод Ліна на комплексній площині
    P = R["poly"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    ts = [-1.5 + 5 * k / 400 for k in range(401)]
    ax = axs[0]
    ax.plot(ts, [horner(P["a"], t) for t in ts], color="#1f77b4", lw=1.8,
            label="P(x) = x^3 - 2x^2 + 3x - 5")
    ax.axhline(0, color="#333333", lw=0.8)
    ax.plot([P["root"]], [0], "o", color="#d62728", ms=7,
            label="x* = %.6f" % P["root"])
    ax.set_xlabel("x")
    ax.set_ylabel("P(x)")
    ax.set_title("Кубічний многочлен")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax = axs[1]
    lr = P["lin_main"]
    ln_ = P["lin_naive"]
    al = [h_[0] for h_ in ln_["hist"]]
    be = [h_[1] for h_ in ln_["hist"]]
    ax.plot(al, be, "o-", ms=3, lw=0.8, color="#7f7f7f",
            label="ітерації Ліна зі старту (0; 1)")
    ax.plot([P["root"]], [0], "o", color="#d62728", ms=7, label="дійсний корінь")
    ax.plot([lr["alpha"]] * 2, [lr["beta"], -lr["beta"]], "s", color="#2ca02c",
            ms=7, label="alpha +- i beta")
    ax.axhline(0, color="#333333", lw=0.6)
    ax.axvline(0, color="#333333", lw=0.6)
    ax.set_xlabel("Re z")
    ax.set_ylabel("Im z")
    ax.set_title("Корені на комплексній площині")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "cubic.png"), dpi=dpi)
    plt.close(fig)

    # --- 6. збіжність методу Ліна
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for lr_, col in ((P["lin_main"], "#1f77b4"), (P["lin_naive"], "#ff7f0e")):
        pa = [abs(h_[2] - P["p_star"]) for h_ in lr_["hist"]]
        ax.semilogy(range(len(pa)), [max(v, 1e-17) for v in pa], "o-", ms=3,
                    lw=1.2, color=col,
                    label="|p_k - p*|, старт %s" % lr_["label"])
    k = list(range(len(P["lin_main"]["hist"])))
    e0 = abs(P["lin_main"]["hist"][0][2] - P["p_star"])
    ax.semilogy(k, [e0 * abs(P["lam"]) ** j for j in k], "--", color="#d62728",
                lw=1, label="теорія: |g'(p*)|^k = %.4f^k" % abs(P["lam"]))
    ax.axhline(EPS, color="#333333", ls=":", lw=1, label="eps = 1e-10")
    ax.set_xlabel("ітерація k")
    ax.set_ylabel("|p_k - p*|")
    ax.set_title("Метод Ліна: лінійна збіжність")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "lin.png"), dpi=dpi)
    plt.close(fig)


# -------------------------------------------------------------------- головна

METHOD_ORDER = ["Проста ітерація", "Ньютон", "Чебишев", "Хорди", "Параболи",
                "Зворотна інтерп. (2 вузли)", "Зворотна інтерп. (3 вузли)"]
THEORY_P = {"Проста ітерація": 1.0, "Ньютон": 2.0, "Чебишев": 3.0,
            "Хорди": (1 + math.sqrt(5)) / 2, "Параболи": 1.839286755,
            "Зворотна інтерп. (2 вузли)": (1 + math.sqrt(5)) / 2,
            "Зворотна інтерп. (3 вузли)": 1.839286755}
EVALS = {"Проста ітерація": "1 F", "Ньютон": "F + F'", "Чебишев": "F + F' + F''",
         "Хорди": "1 F", "Параболи": "1 F", "Зворотна інтерп. (2 вузли)": "1 F",
         "Зворотна інтерп. (3 вузли)": "1 F", "Ейткен (тау грубе)": "2 F",
         "Проста іт. (тау грубе)": "1 F"}


def run_all(Fn, dFn, d2Fn, s, tau, eps):
    """Усі методи для одного кореня; s — словник стартових точок."""
    runs = {}
    runs["Проста ітерація"] = simple_iteration(Fn, s["x0"], tau, eps)
    runs["Ньютон"] = newton(Fn, dFn, s["x0"], eps)
    runs["Чебишев"] = chebyshev(Fn, dFn, d2Fn, s["x0"], eps)
    runs["Хорди"] = chords(Fn, s["l"], s["r"], eps)
    runs["Параболи"] = parabolas(Fn, s["l"], s["r"], s["x0"], eps)
    runs["Зворотна інтерп. (2 вузли)"] = inverse_interp2(Fn, s["l"], s["r"], eps)
    runs["Зворотна інтерп. (3 вузли)"] = inverse_interp3(Fn, s["l"], s["r"],
                                                          s["x0"], eps)
    return runs


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(PLOTS, exist_ok=True)

    # ---------------------------------------------------- п.1 табуляція
    n_nodes = tabulate(F, A, B, H, os.path.join(OUT, "tab.txt"))
    tx, ty = read_table(os.path.join(OUT, "tab.txt"))
    changes = sign_changes(tx, ty)
    print("Табуляція F(x) = cos x - 0.2x: %d вузлів -> out/tab.txt" % n_nodes)
    for l, r, kind in changes:
        print("  зміна знаку на [%5.2f; %5.2f], F %s" % (l, r, kind))

    # корінь A — перший, де F зростає; B — перший, де F спадає, але з
    # протилежним знаком похідної відносно A (див. звіт)
    inc = [c for c in changes if c[2] == "зростає"][0]
    dec = [c for c in changes if c[2] == "спадає" and c[0] > inc[0]][0]
    all_roots = []

    roots = {}
    for key, (l, r, kind) in (("A", inc), ("B", dec)):
        x0 = round((l + r) / 2, 12)
        tau = -1.0 / dF(x0)                         # tau ~ -1/F'(x*)
        # еталонний корінь — Ньютон у 100 знаках
        with localcontext() as ctx:
            ctx.prec = HP_PREC
            xr = Decimal(x0)
            for _ in range(100):
                step = F_hp(xr) / dF_hp(xr)
                xr -= step
                if abs(step) < Decimal("1e-95"):
                    break
            ref_hp = xr
        ref = float(ref_hp)
        # tau F'(x) на всьому відрізку [l, r]
        grid = [l + (r - l) * k / 100 for k in range(101)]
        tf = [tau * dF(x) for x in grid]
        roots[key] = dict(l=l, r=r, kind=kind, x0=x0, tau=tau, ref=ref,
                          ref_hp=ref_hp, dF=dF(ref), d2F=d2F(ref), d3F=d3F(ref),
                          tf_min=min(tf), tf_max=max(tf),
                          q=abs(1 + tau * dF(ref)),
                          FF2=F(x0) * d2F(x0))
        print("Корінь %s: [%g; %g] (%s), x0 = %g, F(x0)F''(x0) = %.3e"
              % (key, l, r, kind, x0, roots[key]["FF2"]))
        print("  F'(x*) = %+.6f, tau = -1/F'(x0) = %+.6f, tau F'(x) на відрізку "
              "[%+.4f; %+.4f], q = |1 + tau F'(x*)| = %.4e"
              % (roots[key]["dF"], tau, min(tf), max(tf), roots[key]["q"]))
        print("  еталон x* = %.16f" % ref)

    for l, r, kind in changes:
        x = newton(F, dF, (l + r) / 2)[0]
        all_roots.append(x)

    # --------------------------------- п.2-4 методи і кількість ітерацій
    TAU_ROUGH = {"A": -0.5, "B": 0.3}
    for key, rt in roots.items():
        s = dict(x0=rt["x0"], l=rt["l"], r=rt["r"])
        raw = run_all(F, dF, d2F, s, rt["tau"], EPS)
        raw["Проста іт. (тау грубе)"] = simple_iteration(F, rt["x0"],
                                                         TAU_ROUGH[key])
        raw["Ейткен (тау грубе)"] = aitken(F, rt["x0"], TAU_ROUGH[key])
        rt["tau_rough"] = TAU_ROUGH[key]
        rt["q_rough"] = abs(1 + TAU_ROUGH[key] * rt["dF"])
        rt["runs"] = {}
        print("Корінь %s, eps = %g:" % (key, EPS))
        for name, (x, n, xs, ok) in raw.items():
            rt["runs"][name] = dict(x=x, n=n, xs=xs, ok=ok, F=F(x),
                                    err=abs(x - rt["ref"]))
            print("  %-28s n = %3d  x = %.15f  |F| = %.1e  |x - x*| = %.1e %s"
                  % (name, n, x, abs(F(x)), abs(x - rt["ref"]),
                     "" if ok else "НЕ ЗБІГСЯ"))

    # ------------------------------ порядок збіжності у 100 знаках
    for key, rt in roots.items():
        rt["hp"] = {}
        with localcontext() as ctx:
            ctx.prec = HP_PREC
            D = Decimal
            s = dict(x0=D(rt["x0"]), l=D(rt["l"]), r=D(rt["r"]))
            raw = run_all(F_hp, dF_hp, d2F_hp, s, D(rt["tau"]), HP_EPS)
            for name, (x, n, xs, ok) in raw.items():
                e = errors(xs, rt["ref_hp"])
                p = order_estimates(e, D("1e-92"))
                ratios = []
                # асимптотичні сталі, перевірка проти теорії
                for k in range(3, len(e)):
                    if e[k] > D("1e-92"):
                        if name in ("Ньютон",):
                            ratios.append(e[k] / e[k - 1] ** 2)
                        elif name == "Чебишев":
                            ratios.append(e[k] / e[k - 1] ** 3)
                        elif name in ("Хорди", "Зворотна інтерп. (2 вузли)"):
                            ratios.append(e[k] / (e[k - 1] * e[k - 2]))
                        elif name in ("Параболи", "Зворотна інтерп. (3 вузли)"):
                            ratios.append(e[k] / (e[k - 1] * e[k - 2] * e[k - 3]))
                        else:
                            ratios.append(e[k] / e[k - 1])
                rt["hp"][name] = dict(n=n, e=e, ps=p, p=p[-1] if p else float("nan"),
                                      C=float(ratios[-1]) if ratios else float("nan"))
        c2 = abs(rt["d2F"] / (2 * rt["dF"]))
        c3 = abs(rt["d3F"] / (6 * rt["dF"]))
        rt["C_theory"] = {"Проста ітерація": rt["q"], "Ньютон": c2,
                          "Чебишев": abs(2 * c2 * c2 - (rt["d3F"] / (6 * rt["dF"]))),
                          "Хорди": c2, "Зворотна інтерп. (2 вузли)": c2,
                          "Параболи": c3,
                          "Зворотна інтерп. (3 вузли)": abs(
                              2 * c2 * c2 - rt["d3F"] / (6 * rt["dF"]))}
        print("Порядок збіжності, корінь %s (100 знаків, eps = 1e-70):" % key)
        for name in METHOD_ORDER:
            hp = rt["hp"][name]
            print("  %-28s n = %3d  p_k: %s (теорія %.4f)  C = %.6f (теорія %.6f)"
                  % (name, hp["n"], ", ".join("%.3f" % v for v in hp["ps"][-3:]),
                     THEORY_P[name], hp["C"], rt["C_theory"][name]))

    # -------------------------------------------- залежність від tau
    cap = 1000
    for key, rt in roots.items():
        hi = -2.0 / rt["dF"]
        lo, top = (hi - 0.3, 0.3) if hi < 0 else (-0.3, hi + 0.3)
        sw = []
        steps = 400
        for k in range(steps + 1):
            t = lo + (top - lo) * k / steps
            if t == 0:
                continue
            x, n, _, ok = simple_iteration(F, rt["x0"], t, EPS, cap)
            other = ok and abs(x - rt["ref"]) > 1e-6     # збігся, але до іншого кореня
            sw.append((t, n, ok and not other, other))
        rt["sweep"] = sw
        conv = [s_[0] for s_ in sw if s_[2]]
        rt["sweep_other"] = [s_[0] for s_ in sw if s_[3]]
        rt["sweep_range"] = (min(conv), max(conv))
        rt["sweep_best"] = min((s_ for s_ in sw if s_[2]), key=lambda s_: s_[1])
        rt["sweep_hi"] = hi
        print("Корінь %s: до x* збігається при tau у [%.4f; %.4f] (теорія %s, "
              "ліміт %d ітерацій), мінімум %d ітерацій при tau = %.4f; "
              "до іншого кореня: %d значень tau"
              % (key, min(conv), max(conv),
                 "(%.4f; 0)" % hi if hi < 0 else "(0; %.4f)" % hi, cap,
                 rt["sweep_best"][1], rt["sweep_best"][0],
                 len(rt["sweep_other"])))

    # ------------------------------------ п.5-8 алгебраїчне рівняння
    write_poly(os.path.join(OUT, "poly.txt"), POLY)
    a = read_poly(os.path.join(OUT, "poly.txt"))
    m = len(a) - 1
    print("Многочлен з out/poly.txt: m = %d, a = %s" % (m, a))
    # похідна 3x^2 - 4x + 3 і дискримінант кубіки
    dd = (2 * a[2]) ** 2 - 4 * (3 * a[3]) * a[1]
    A3, B3, C3, D3 = a[3], a[2], a[1], a[0]
    disc3 = (18 * A3 * B3 * C3 * D3 - 4 * B3 ** 3 * D3 + B3 ** 2 * C3 ** 2
             - 4 * A3 * C3 ** 3 - 27 * A3 ** 2 * D3 ** 2)
    cauchy = 1 + max(abs(v) for v in a[:-1]) / abs(a[-1])
    print("  дискримінант P'(x): %g, дискримінант кубіки: %g, |x| <= %g"
          % (dd, disc3, cauchy))
    ptx = [round(A + i * H, 12) for i in range(n_nodes)]
    pty = [horner(a, x) for x in ptx]
    pch = sign_changes(ptx, pty)
    print("  зміна знаку P(x): %s" % pch)
    x0p = round((pch[0][0] + pch[0][1]) / 2, 12)
    nh = {}
    for lbl, x0_ in (("середина [%.1f; %.1f]" % pch[0][:2], x0p),
                     ("оцінка Вієта -a2/a3", -a[2] / a[3]),
                     ("межа Коші", cauchy)):
        x, n, xs, ok, bq = newton_horner(a, x0_)
        nh[lbl] = dict(x0=x0_, x=x, n=n, xs=xs, ok=ok, b=bq)
        print("  Ньютон-Горнер з x0 = %-10g (%s): n = %d, x = %.15f, P(x) = %.1e"
              % (x0_, lbl, n, x, horner(a, x)))
    main_nh = nh["середина [%.1f; %.1f]" % pch[0][:2]]
    root = main_nh["x"]
    bq = main_nh["b"]                       # P(x) = (x - x*)(b3 x^2 + b2 x + b1) + b0
    p_star = bq[2] / bq[3]
    q_star = bq[1] / bq[3]
    b2s = a[2] - p_star * a[3]
    lam = a[3] * (a[1] * b2s - 2 * a[0] * a[3]) / b2s ** 3
    print("  частка: x^2 %+.12f x %+.12f, p* = %.12f, q* = %.12f, g'(p*) = %.6f"
          % (p_star, q_star, p_star, q_star, lam))

    # ------------------------------------------------------- п.9 метод Ліна
    alpha_v = (-a[2] / a[3] - x0p) / 2
    beta_v = math.sqrt(-a[0] / a[3] / x0p - alpha_v ** 2)
    starts = [("(0; 1)", 0.0, 1.0),
              ("Вієт: (%.3f; %.3f)" % (alpha_v, beta_v), alpha_v, beta_v),
              ("(1; 1)", 1.0, 1.0),
              ("(-3; 3)", -3.0, 3.0),
              ("(5; 5)", 5.0, 5.0),
              ("частка Н.-Г.", -p_star / 2, math.sqrt(q_star - p_star ** 2 / 4))]
    lin_rows = []
    lin_runs = {}
    alpha_s, beta_s = -p_star / 2, math.sqrt(q_star - p_star ** 2 / 4)
    for lbl, al0, be0 in starts:
        al, be, n, hist, status = lin(a, al0, be0)
        lin_runs[lbl] = dict(alpha=al, beta=be, n=n, hist=hist, status=status,
                             label=lbl)
        err = None if al is None else max(abs(al - alpha_s), abs(be - beta_s))
        lin_rows.append((lbl, al0, be0, n, status, al, be, err))
        print("  Лін зі старту %-22s n = %4d  %s  %s"
              % (lbl, n, status,
                 "" if al is None else "%.12f +- %.12f i" % (al, be)))
    lr = lin_runs[starts[1][0]]
    al, be = lr["alpha"], lr["beta"]
    z1, z2 = complex(al, be), complex(al, -be)
    pz1, pz2 = horner(a, z1), horner(a, z2)
    vieta = (root + z1 + z2, root * z1 + root * z2 + z1 * z2, root * z1 * z2)
    print("  P(alpha + i beta) = %s, |P| = %.1e" % (pz1, abs(pz1)))
    print("  Вієт: сума %.12f (2), попарні %.12f (3), добуток %.12f (5)"
          % (vieta[0].real, vieta[1].real, vieta[2].real))
    # фактичне відношення сусідніх похибок p наприкінці
    ph = [h_[2] for h_ in lr["hist"]]
    rat = [(ph[k + 1] - p_star) / (ph[k] - p_star)
           for k in range(len(ph) - 1) if abs(ph[k] - p_star) > 1e-8]
    print("  відношення (p_k+1 - p*)/(p_k - p*) -> %.6f (теорія g'(p*) = %.6f)"
          % (rat[-1], lam))
    lin_runs[starts[0][0]]["label"] = "(0; 1)"
    lr["label"] = "за Вієтом"

    with open(os.path.join(OUT, "lin.txt"), "w", encoding="utf-8") as fh:
        fh.write("# Метод Ліна, старт %s\n" % starts[1][0])
        fh.write("%4s %20s %20s %20s %20s\n" % ("k", "alpha", "beta", "p", "q"))
        for k, h_ in enumerate(lr["hist"]):
            fh.write("%4d %20.15f %20.15f %20.15f %20.15f\n" % ((k,) + h_))

    with open(os.path.join(OUT, "iterations.txt"), "w", encoding="utf-8") as fh:
        fh.write("# Кількість ітерацій до eps = %g\n" % EPS)
        for key, rt in roots.items():
            fh.write("# Корінь %s, x* = %.16f\n" % (key, rt["ref"]))
            for name, res in rt["runs"].items():
                fh.write("%-30s %4d  %.16f  %.2e\n"
                         % (name, res["n"], res["x"], res["err"]))

    R = dict(tab_x=tx, tab_y=ty, changes=changes, roots=roots,
             all_roots=all_roots, n_nodes=n_nodes, sweep_cap=cap,
             tau_rough=TAU_ROUGH,
             poly=dict(a=a, m=m, dd=dd, disc3=disc3, cauchy=cauchy, pch=pch,
                       nh=nh, root=root, b=bq, p_star=p_star, q_star=q_star,
                       lam=lam, lin_rows=lin_rows, lin_runs=lin_runs,
                       lin_main=lr, lin_naive=lin_runs[starts[0][0]],
                       alpha_s=alpha_s, beta_s=beta_s,
                       z=(z1, z2), pz=(pz1, pz2), vieta=vieta,
                       lin_ratio=rat[-1]))
    draw_plots(R)
    print("Графіки -> plots/function.png, conv_A.png, conv_B.png, order.png,")
    print("           tau_sweep.png, cubic.png, lin.png")
    return R


if __name__ == "__main__":
    main()
