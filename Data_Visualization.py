import numpy as np
import matplotlib.pyplot as plt

def basic_plot(t, data, xtitle, ytitle, labels=None, colors=None):
    plt.figure()

    if isinstance(data, (list, tuple)):
        for i, y in enumerate(data):
            color = colors[i] if colors is not None else None
            plt.plot(t, y, color=color)

    else:
        data = np.asarray(data)

        if data.ndim == 1:
            color = colors[0] if colors is not None else None
            plt.plot(t, data, color=color)

        elif data.ndim == 2:
            for i in range(data.shape[1]):
                color = colors[i] if colors is not None else None
                plt.plot(t, data[:, i], color=color)

        else:
            raise ValueError("data must be 1D, 2D, or a list of 1D arrays")

    plt.xlabel(xtitle)
    plt.ylabel(ytitle)

    if labels is not None:
        plt.legend(labels, loc='upper right')

    plt.grid()
    plt.tight_layout()

# -------------------------------
# XY Trajectory
# -------------------------------
def plot_xy_trajectory(pose, title="X vs Y Trajectory", label=None, show_start_end=True,):
    plt.rcParams.update({
        'font.size': 25,
        'font.weight': 'bold',
        'axes.labelweight': 'bold',
        'axes.titleweight': 'bold',
        'lines.linewidth': 1.5,
        'font.family': 'Times New Roman',
        'savefig.dpi': 300,        # add this
        'figure.dpi': 300          # add this for screen preview too
    })
    pose = np.asarray(pose)
    x = pose[:, 0]
    y = pose[:, 1]

    plt.figure(figsize=(6, 6))
    plt.plot(x, y, label=label)

    if show_start_end and len(x) > 0:
        plt.scatter(x[0], y[0], marker="o", label="Start")
        plt.scatter(x[-1], y[-1], marker="x", label="End")

    plt.title(title)
    plt.xlabel("X [mm]")
    plt.ylabel("Y [mm]")
    plt.axis("equal")
    plt.grid(True)
    if label is not None or show_start_end:
        plt.legend()
    plt.tight_layout()

def _as_desired_array(desired, t):
    """
    Convert desired input (None | scalar | array-like | callable) to an array aligned with t.
    """
    if desired is None:
        return None

    t = np.asarray(t)

    if callable(desired):
        y = np.asarray(desired(t), dtype=float)
        if y.shape[0] != t.shape[0]:
            raise ValueError("Callable desired(t) must return array of same length as t.")
        return y

    if np.ndim(desired) == 0:
        return np.full_like(t, float(desired), dtype=float)

    y = np.asarray(desired, dtype=float)
    if y.shape[0] != t.shape[0]:
        raise ValueError("Desired array must have same length as t.")
    return y

def rolling_average(x, window):
    """
    Simple windowed rolling average (centered) using convolution.
    window <= 1 disables smoothing and returns original array.
    """
    x = np.asarray(x, dtype=float)
    if window is None or int(window) <= 1:
        return x
    w = int(window)
    kernel = np.ones(w, dtype=float) / w
    return np.convolve(x, kernel, mode="same")




# -------------------------------
# X(t) and Y(t)
# -------------------------------
def plot_xy_vs_time(
    t,
    pose,
    title="Position vs Time",
):
    t = np.asarray(t)
    pose = np.asarray(pose)

    x = pose[:, 0]
    y = pose[:, 1]

    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    axs[0].plot(t, x)
    axs[0].set_title("X vs Time")
    axs[0].set_ylabel("X [mm]")
    axs[0].grid(True)

    axs[1].plot(t, y)
    axs[1].set_title("Y vs Time")
    axs[1].set_xlabel("Time [s]")
    axs[1].set_ylabel("Y [mm]")
    axs[1].grid(True)

    fig.suptitle(title)
    fig.tight_layout()


# -------------------------------
# Pose Raw vs Filtered
# -------------------------------
def plot_pose_raw_vs_filtered(
    t,
    pose_raw,
    pose_filt,
    title="Pose: Raw vs Filtered",
):
    t = np.asarray(t)
    pr = np.asarray(pose_raw)
    pf = np.asarray(pose_filt)

    fig, axs = plt.subplots(3, 1, figsize=(9, 7), sharex=True)

    # X
    axs[0].plot(t, pr[:, 0], label="Raw")
    axs[0].plot(t, pf[:, 0], label="Filtered")
    axs[0].set_ylabel("X [mm]")
    axs[0].grid(True)
    axs[0].legend()

    # Y
    axs[1].plot(t, pr[:, 1], label="Raw")
    axs[1].plot(t, pf[:, 1], label="Filtered")
    axs[1].set_ylabel("Y [mm]")
    axs[1].grid(True)
    axs[1].legend()

    # Yaw
    axs[2].plot(t, pr[:, 2], label="Raw")
    axs[2].plot(t, pf[:, 2], label="Filtered")
    axs[2].set_xlabel("Time [s]")
    axs[2].set_ylabel("Yaw [rad]")
    axs[2].grid(True)
    axs[2].legend()

    fig.suptitle(title)
    fig.tight_layout()

# -------------------------------
# Velocity Raw vs Filtered
# -------------------------------
def plot_velocity_raw_vs_filtered(
    t,
    lin_vel_raw,
    ang_vel_raw,
    lin_vel_filt,
    ang_vel_filt,
    title="Velocity: Raw vs Filtered",
):
    t = np.asarray(t)
    v_r = np.asarray(lin_vel_raw)
    w_r = np.asarray(ang_vel_raw)
    v_f = np.asarray(lin_vel_filt)
    w_f = np.asarray(ang_vel_filt)

    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    axs[0].plot(t, v_r, label="Raw")
    axs[0].plot(t, v_f, label="Filtered")
    axs[0].set_title("Linear Velocity")
    axs[0].set_ylabel("v [mm/s]")
    axs[0].grid(True)
    axs[0].legend()

    axs[1].plot(t, w_r, label="Raw")
    axs[1].plot(t, w_f, label="Filtered")
    axs[1].set_title("Angular Velocity")
    axs[1].set_xlabel("Time [s]")
    axs[1].set_ylabel("w [rad/s]")
    axs[1].grid(True)
    axs[1].legend()

    fig.suptitle(title)
    fig.tight_layout()

# -------------------------------
# Velocities vs Time
# -------------------------------
def plot_velocities(
    t,
    lin_vel,
    ang_vel,
    v_des=None,
    w_des=None,
    title="Velocities vs Time",
):
    t = np.asarray(t)
    lin_vel = np.asarray(lin_vel)
    ang_vel = np.asarray(ang_vel)

    v_des_arr = _as_desired_array(v_des, t)
    w_des_arr = _as_desired_array(w_des, t)

    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    # Linear velocity
    axs[0].plot(t, lin_vel, label="Measured")
    if v_des_arr is not None:
        axs[0].plot(t, v_des_arr, linestyle="--", label="Desired")
    axs[0].set_title("Linear Velocity")
    axs[0].set_ylabel("v [mm/s]")
    axs[0].grid(True)
    axs[0].legend()

    # Angular velocity
    axs[1].plot(t, ang_vel, label="Measured")
    if w_des_arr is not None:
        axs[1].plot(t, w_des_arr, linestyle="--", label="Desired")
    axs[1].set_title("Angular Velocity")
    axs[1].set_xlabel("Time [s]")
    axs[1].set_ylabel("w [rad/s]")
    axs[1].grid(True)
    axs[1].legend()

    fig.suptitle(title)
    fig.tight_layout()


# -------------------------------
# Accelerations vs Time
# -------------------------------
# -------------------------------
# Accelerations vs Time (with optional rolling average)
# -------------------------------
def plot_accelerations(
    t,
    lin_acc,
    ang_acc,
    a_des=None,
    alpha_des=None,
    title="Accelerations vs Time",
    window=1,
    plot_raw=True,
):
    """
    window: rolling average window size (samples). window<=1 disables.
    plot_raw: if True, plot raw + smoothed; if False, plot only smoothed.
    """
    t = np.asarray(t)
    lin_acc = np.asarray(lin_acc)
    ang_acc = np.asarray(ang_acc)

    a_des_arr = _as_desired_array(a_des, t)
    alpha_des_arr = _as_desired_array(alpha_des, t)

    lin_acc_s = rolling_average(lin_acc, window)
    ang_acc_s = rolling_average(ang_acc, window)

    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    # Linear acceleration
    if plot_raw:
        axs[0].plot(t, lin_acc, alpha=0.35, label="Measured (raw)")
    axs[0].plot(t, lin_acc_s, label=f"Measured (roll avg, w={int(window)})" if int(window) > 1 else "Measured")
    if a_des_arr is not None:
        axs[0].plot(t, a_des_arr, linestyle="--", label="Desired")
    axs[0].set_title("Linear Acceleration")
    axs[0].set_ylabel("a [mm/s²]")
    axs[0].grid(True)
    axs[0].legend()

    # Angular acceleration
    if plot_raw:
        axs[1].plot(t, ang_acc, alpha=0.35, label="Measured (raw)")
    axs[1].plot(t, ang_acc_s, label=f"Measured (roll avg, w={int(window)})" if int(window) > 1 else "Measured")
    if alpha_des_arr is not None:
        axs[1].plot(t, alpha_des_arr, linestyle="--", label="Desired")
    axs[1].set_title("Angular Acceleration")
    axs[1].set_xlabel("Time [s]")
    axs[1].set_ylabel("α [rad/s²]")
    axs[1].grid(True)
    axs[1].legend()

    fig.suptitle(title)
    fig.tight_layout()

def analyze_dt_histogram(time_array, bins=30, title="dt Histogram"):
    """
    Plots histogram of dt values and prints timing statistics.
    """

    t = np.asarray(time_array, dtype=float)

    if t.size < 2:
        print("Not enough samples to compute dt.")
        return

    dt = np.diff(t)

    # Stats
    dt_avg = np.mean(dt)
    dt_min = np.min(dt)
    dt_max = np.max(dt)
    dt_std = np.std(dt)
    freq_avg = 1.0 / dt_avg if dt_avg > 0 else np.nan

    # print("------ dt Statistics ------")
    # print(f"Samples:      {len(dt)}")
    # print(f"Average dt:   {dt_avg:.6f} s")
    # print(f"Min dt:       {dt_min:.6f} s")
    # print(f"Max dt:       {dt_max:.6f} s")
    # print(f"Std dev dt:   {dt_std:.6f} s")
    print(f"Avg freq:     {freq_avg:.2f} Hz")
    # print("---------------------------")

    # Histogram
    plt.figure(figsize=(7,4))
    plt.hist(dt, bins=bins, edgecolor='black', alpha=0.7)
    plt.axvline(dt_avg, color='red', linestyle='--',
                label=f"Avg Hz = {1/dt_avg:.4f}Hz")
    plt.title(title)
    plt.xlabel("dt [s]")
    plt.ylabel("Count")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()


def plot_accel_and_angvel(
    t,
    lin_acc_meas,
    ang_vel_meas,
    lin_acc_des,
    ang_vel_des,
    title="Linear Acceleration & Angular Velocity Tracking"
    ):
        """
        All desired inputs must be arrays the same length as t.
        """

        t = np.asarray(t)
        lin_acc_meas = np.asarray(lin_acc_meas)
        ang_vel_meas = np.asarray(ang_vel_meas)
        lin_acc_des = np.asarray(lin_acc_des)
        ang_vel_des = np.asarray(ang_vel_des)

        if not (len(t) == len(lin_acc_meas) == len(ang_vel_meas)
                == len(lin_acc_des) == len(ang_vel_des)):
            raise ValueError("All input arrays must have same length")

        fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

        # Linear Acceleration
        axs[0].plot(t, lin_acc_meas, label="Measured")
        axs[0].plot(t, lin_acc_des, linestyle="--", label="Desired")
        axs[0].set_ylabel("Linear Accel [mm/s²]")
        axs[0].set_title("Linear Acceleration")
        axs[0].grid(True)
        axs[0].legend()

        # Angular Velocity
        axs[1].plot(t, ang_vel_meas, label="Measured")
        axs[1].plot(t, ang_vel_des, linestyle="--", label="Desired")
        axs[1].set_xlabel("Time [s]")
        axs[1].set_ylabel("Angular Velocity [rad/s]")
        axs[1].set_title("Angular Velocity")
        axs[1].grid(True)
        axs[1].legend()

        fig.suptitle(title)
        fig.tight_layout()

def plot_all_xy_trajectories(
    pose_f,
    labels=None,
    colors=None,
    show_start_end=True
):
    """
    pose_f: array of shape (T, N, 3)
    labels: optional list of robot names (length N)
    colors: optional list of colors (length N)
    """

    pose_f = np.asarray(pose_f)
    num_bots = pose_f.shape[1]

    plt.figure(figsize=(7, 7))

    for i in range(num_bots):
        x = pose_f[:, i, 0]
        y = pose_f[:, i, 1]

        # Mask NaNs (invisible periods)
        mask = ~np.isnan(x) & ~np.isnan(y)
        if not np.any(mask):
            continue

        label = labels[i] if labels is not None and i < len(labels) else f"Robot {i}"

        color = colors[i] if colors is not None and i < len(colors) else None

        plt.plot(
            x[mask],
            y[mask],
            label=label,
            color=color,
            linewidth=3
        )

        if show_start_end:
            first = np.argmax(mask)
            last = len(mask) - 1 - np.argmax(mask[::-1])

            plt.scatter(
                x[first],
                y[first],
                marker="o",
                color=color
            )

            plt.scatter(
                x[last],
                y[last],
                marker="x",
                color=color
            )

    plt.xlabel("X Position (m)", fontsize=14)
    plt.ylabel("Y Position (m)", fontsize=14)

    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.axis("equal")
    plt.grid(True)
    plt.legend(fontsize=12)
    plt.tight_layout()

def plot_all_linear_velocity(t, lin_vel_f, labels=None):
    """
    t: (T,)
    lin_vel_f: (T, N)
    """

    t = np.asarray(t)
    lin_vel_f = np.asarray(lin_vel_f)
    num_bots = lin_vel_f.shape[1]

    plt.figure(figsize=(9, 5))

    for i in range(num_bots):
        v = lin_vel_f[:, i]
        mask = ~np.isnan(v)

        label = labels[i] if labels is not None and i < len(labels) else f"Robot {i}"
        plt.plot(t[mask], v[mask], label=label)

    plt.xlabel("Time [s]")
    plt.ylabel("Linear Velocity [mm/s]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

def plot_all_angular_velocity(t, ang_vel_f, labels=None):
    """
    t: (T,)
    ang_vel_f: (T, N)
    """

    t = np.asarray(t)
    ang_vel_f = np.asarray(ang_vel_f)
    num_bots = ang_vel_f.shape[1]

    plt.figure(figsize=(9, 5))

    for i in range(num_bots):
        w = ang_vel_f[:, i]
        mask = ~np.isnan(w)

        label = labels[i] if labels is not None and i < len(labels) else f"Robot {i}"
        plt.plot(t[mask], w[mask], label=label)

    plt.xlabel("Time [s]")
    plt.ylabel("Angular Velocity [rad/s]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()


def plot_all_linear_acceleration(t, lin_acc, labels=None, window=1):
    """
    t: (T,)
    lin_acc: (T, N)
    window: rolling average window (<=1 disables smoothing)
    """

    t = np.asarray(t)
    lin_acc = np.asarray(lin_acc)
    num_bots = lin_acc.shape[1]

    plt.figure(figsize=(9, 5))

    for i in range(num_bots):
        a = lin_acc[:, i]
        mask = ~np.isnan(a)

        if window is not None and window > 1:
            a = rolling_average(a, window)

        label = labels[i] if labels is not None and i < len(labels) else f"Robot {i}"
        plt.plot(t[mask], a[mask], label=label)

    plt.xlabel("Time [s]")
    plt.ylabel("Linear Acceleration [mm/s²]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()