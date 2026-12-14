import numpy as np, xml.etree.ElementTree as et
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares

u = et.parse("source/robot_lab/data/Robots/atdog/dog_w1/urdf/dog_w1.urdf")


def arr(s):
    return np.fromstring(s, sep=" ")


legs = ["FR", "FL", "RR", "RL"]


def chain(l):
    out = []
    for j in ["hip", "thigh", "calf", "foot"]:
        a = u.find(f"joint[@name='{l}_{j}_joint']")
        o = a.find("origin")
        b = u.find("link[@name='%s']/inertial" % a.find("child").get("link"))
        out.append(
            (
                arr(o.get("xyz")),
                R.from_euler("xyz", arr(o.get("rpy"))).as_matrix(),
                float(b.find("mass").get("value")),
                arr(b.find("origin").get("xyz")),
            )
        )
    return out


chains = list(map(chain, legs))


def fk(i, q):
    p = np.zeros(3)
    r = np.eye(3)
    m = np.zeros(3)
    for (d, a, w, c), x in zip(chains[i], [*q, 0]):
        p = p + r @ d
        r = r @ a @ R.from_euler("z", x).as_matrix()
        m += w * (p + r @ c)
    return p, m


Q = np.array([[0.0, -0.8, 0], [0, 0.8, 0]] * 2)


# 只在离线初始化时使用 URDF，生成关节序列。动作顺序 FR FL RR RL。
def generate(early=False, release=False):
    from scipy.optimize import nnls
    from scipy.interpolate import PchipInterpolator

    # 时间步、机身位置、四轮纵坐标、机身侧移
    keys = np.array(
        [
            [0, -0.46, -0.20, -0.20, -0.72, -0.72, 0],
            [28, -0.36, -0.10, -0.10, -0.62, -0.62, 0],
            [74, -0.132, -0.09, -0.09, -0.344, -0.344, 0],
            [94, -0.115, -0.085, -0.085, -0.356, -0.344, -0.078],
            [125, -0.09, -0.085, 0.42, -0.405, -0.326, -0.027],
            [140, -0.09, -0.085, 0.42, -0.397, -0.325, 0.015],
            [171, -0.06, 0.42, 0.42, -0.30, -0.30, 0],
            [260, 0.438, 0.646, 0.646, -0.078, -0.078, 0],
            [275, 0.438, 0.646, 0.646, -0.078, -0.078, -0.015],
            [306, 0.45, 0.68, 0.68, -0.075, 0.415, 0],
            [325, 0.49, 0.71, 0.71, -0.060, 0.41, 0.090],
            [356, 0.56, 0.75, 0.75, 0.42, 0.42, 0.025],
            [400, 0.71, 0.97, 0.97, 0.45, 0.45, 0],
            [425, 0.80, 1.06, 1.06, 0.54, 0.54, 0],
        ]
    )
    steps = np.arange(426)
    curve = PchipInterpolator(keys[:, 0], keys[:, 1:])(steps)
    lift = np.zeros((len(steps), 4))
    for t, i in [(94, 1), (140, 0), (275, 3), (325, 2)]:
        lift[t : t + 32, i] = np.sin(np.linspace(0, np.pi, 32)) ** 1.4
    if early or release:
        # 右侧轮先抬高，再缩短水平摆动时间，减少在近岸边缘滚动。
        for t, i in [(140, 0), (325, 2)]:
            phase = np.linspace(0, 1, 32)
            swing = np.clip((phase - 0.14) / 0.78, 0.0, 1.0)
            blend = swing**2 * (3 - 2 * swing)
            curve[t : t + 32, i + 1] = curve[t, i + 1] + blend * (
                curve[t + 31, i + 1] - curve[t, i + 1]
            )
            lift[t : t + 32, i] = np.sin(phase * np.pi) ** 0.80
    if release:
        # 左后轮名义落地后四个控制步启动右后摆动，水平运动略晚于卸载。
        lift[310:357, 2] = 0
        phase = np.linspace(0, 1, 32)
        lift[310:342, 2] = np.sin(phase * np.pi) ** 0.85
        curve[310:357, 3] = PchipInterpolator(
            [310, 315, 338, 341, 356], [curve[310, 3], -0.074, 0.409, 0.42, 0.42]
        )(steps[310:357])
    q = Q.copy()
    out = []
    for row, s in zip(curve, lift):
        x = row[0]
        p = np.stack(
            [
                row[1:5] - x,
                [-0.222, 0.222, -0.222, 0.222] - row[5],
                -0.2235 + 0.077 * s,
            ],
            1,
        )
        jac = []
        gravity = []
        com = np.zeros(3)
        for i in range(4):
            q[i] = least_squares(lambda a: fk(i, a)[0] - p[i], q[i], max_nfev=12).x
            a, b = fk(i, q[i])
            com += b
            delta = [fk(i, q[i] + v) for v in np.eye(3) * 1e-5]
            jac.append([(u[2] - a[2]) * 1e5 for u, v in delta])
            gravity.append([(v[2] - b[2]) * 981000 for u, v in delta])
        A = np.stack([np.ones(4), p[:, 0] * 5, p[:, 1] * 5])
        f = nnls(
            np.vstack([A, np.diag(0.12 + np.minimum(1, s * 5) * 15)]),
            [1, *(com[:2] * 5 / 17.2), 0, 0, 0, 0],
        )[0]
        z = np.array(jac)
        target = q + (np.array(gravity) - z * f[:, None] * 169) / 25
        out.append(np.r_[target.flatten(), q.flatten(), z.flatten(), f])
    v = np.array(out)
    # 补偿摆腿带来的轮轴旋转
    omega = (
        np.gradient(v[:, 12:24].reshape(-1, 4, 3)[:, :, 1:].sum(2), axis=0)
        * 50
        * np.array([-1, 1, -1, 1])
    )
    wheels = np.gradient(curve[:, 1:5], axis=0) * 50 / 0.0765 - omega
    np.save(
        "release.npy" if release else "early.npy" if early else "stride3.npy",
        np.c_[v, wheels, curve, lift].astype("f"),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--early", action="store_true")
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    generate(args.early, args.release)
