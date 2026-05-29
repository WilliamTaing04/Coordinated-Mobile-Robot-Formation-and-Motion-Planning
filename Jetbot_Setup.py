import socket
import struct
import time
import numpy as np
import cv2
import math
import AprilTags

class Jetbot():
    def __init__(self, id, IP, controller, X_lead, Y_lead, role=0, tau_pose=0.2, tau_vel=0.0, radius=0.0):
        self.id = id                    # tag id
        self.IP = str(IP)               # network IP addr
        self.controller = controller    # controller
        self.X_lead = X_lead            # X edge leader
        self.Y_lead = Y_lead            # Y edge leader
        self.role = role                # 0-follower 1-leader 2-obstacle
        self.visible = 0                # 0-not seen 1-seen
        self.time_meas = None           # time of measurement
        self.prev_time_meas = None      # time of previous measurement
        self.pose = None                # [x, y, theta]
        self.prev_pose = None           # [x, y, theta]
        self.pose_f = None              # [x, y, theta] (filtered)
        self.prev_pose_f = None         # [x, y, theta] (filtered)
        self.yaw_unwrapped = None       # [rad] yaw/theta (unwrapped)
        self.prev_yaw_raw = None        # [rad] yaw/theta (wrapped)
        self.lin_vel = None             # mm/s
        self._prev_lin_vel = 0          # mm/s
        self.lin_vel_f = 0.0            # mm/s (filtered)
        self.prev_lin_vel_f = 0.0       # mm/s (filtered)
        self.ang_vel = None             # rad/s
        self.prev_ang_vel = 0           # rad/s
        self.ang_vel_f = 0.0            # rad/s (filtered)
        self.prev_ang_vel_f = 0.0       # rad/s (filtered)
        self.lin_acc = None             # mm/s^2
        self.prev_lin_acc = 0           # mm/s^2
        self.ang_acc = None             # rad/s^2
        self.prev_ang_acc = 0           # rad/s^2
        self.tau_pose = tau_pose        # sec   (exponential moving average)
        self.tau_vel  = tau_vel         # sec 0 disables vel filtering  (exponential moving average)
        self.radius = radius            # radius of obstacle
        self.last_print_time = time.time()

    def update_meas(self, pose, time_meas):
        pose = np.asarray(pose, dtype=float).copy()
        time_meas = float(time_meas)
        # Check for first update
        if self.pose is None or self.time_meas is None:
            self.pose = pose
            self.prev_pose = pose.copy()
            self.prev_yaw_raw = pose[2]
            self.yaw_unwrapped = pose[2]
            self.pose_f = pose.copy()
            self.prev_pose_f = pose.copy()
            self.time_meas = time_meas
            self.prev_time_meas = time_meas

            self.lin_vel = 0.0
            self.ang_vel = 0.0
            self.lin_acc = 0.0
            self.ang_acc = 0.0
            return
        
        # Update time measured
        self.prev_time_meas = self.time_meas
        self.time_meas = time_meas
        dt = self.time_meas - self.prev_time_meas

        # Check for dt contraints
        if dt <= 1e-6:
            return
        if dt > 0.2:   # ignore dt > 200ms 
            # Update pose/time
            self.prev_pose = self.pose
            self.pose = pose
            self.prev_pose_f = self.pose_f.copy()
            self.pose_f = pose.copy() 
            self.prev_yaw_raw = pose[2]
            self.yaw_unwrapped = pose[2]
            self.prev_time_meas = self.time_meas
            return

        # Update pose
        self.prev_pose = self.pose
        self.pose = pose

        # Unwrap yaw
        dyaw = self.wrap_to_pi(self.pose[2] - self.prev_yaw_raw)
        self.yaw_unwrapped = self.yaw_unwrapped + dyaw
        self.prev_yaw_raw = self.pose[2]
        
        # LPF pose
        alpha_pose = dt / (self.tau_pose + dt) if self.tau_pose > 0 else 1.0
        self.prev_pose_f = self.pose_f.copy()

        # filter x,y
        self.pose_f[0] = (1 - alpha_pose) * self.pose_f[0] + alpha_pose * self.pose[0]
        self.pose_f[1] = (1 - alpha_pose) * self.pose_f[1] + alpha_pose * self.pose[1]
        # filter unwrapped yaw
        self.pose_f[2] = (1 - alpha_pose) * self.pose_f[2] + alpha_pose * self.yaw_unwrapped

        # Differentiate filtered pose to get velocity
        self._prev_lin_vel = self.lin_vel
        self.prev_ang_vel = self.ang_vel

        dx = self.pose_f[0] - self.prev_pose_f[0]
        dy = self.pose_f[1] - self.prev_pose_f[1]

        # Calculate velocities using filtered valueus
        yaw_prev = self.prev_pose_f[2]
        self.lin_vel = (dx*np.cos(yaw_prev)+dy*np.sin(yaw_prev)) / dt
        self.ang_vel = (self.pose_f[2] - self.prev_pose_f[2]) / dt

        # LPF velocity
        if self.tau_vel > 0:
            alpha_vel = dt / (self.tau_vel + dt)
            self._prev_lin_vel_f = self.lin_vel_f
            self.prev_ang_vel_f = self.ang_vel_f
            self.lin_vel_f = (1 - alpha_vel) * self.lin_vel_f + alpha_vel * self.lin_vel
            self.ang_vel_f = (1 - alpha_vel) * self.ang_vel_f + alpha_vel * self.ang_vel
            vel_for_acc_lin = self.lin_vel_f
            vel_for_acc_ang = self.ang_vel_f
            prev_vel_for_acc_lin = self._prev_lin_vel_f
            prev_vel_for_acc_ang = self.prev_ang_vel_f
        else:
            vel_for_acc_lin = self.lin_vel
            vel_for_acc_ang = self.ang_vel
            prev_vel_for_acc_lin = self._prev_lin_vel
            prev_vel_for_acc_ang = self.prev_ang_vel

        # Diferentiate velocity to get acceleration
        self.prev_lin_acc = self.lin_acc
        self.prev_ang_acc = self.ang_acc
        self.lin_acc = (vel_for_acc_lin - prev_vel_for_acc_lin) / dt
        self.ang_acc = (vel_for_acc_ang - prev_vel_for_acc_ang) / dt
    
    def get_dist_theta(self, agent):
        if self.pose_f is None or agent is None or agent.pose_f is None:
            print('Error: get_dist_theta None return')
            return None
        
        # Slice pose
        x1, y1, theta1 = self.pose_f
        x2, y2, theta2 = agent.pose_f

        # Calculate dist and theta
        d = np.sqrt((x2-x1)*(x2-x1)+(y2-y1)*(y2-y1))
        theta = self.wrap_to_pi(np.atan2(y2-y1, x2-x1) - theta1)

        return d, self.lin_vel_f, theta

    def get_obst_meas(self, jetbot_array):
        dt = self.time_meas - self.prev_time_meas

        obst_meas = []  # create array for obstacle measurements

        for obstacle in jetbot_array:
            if obstacle.role == 2:    # check for obstacle
                R_g2a = np.array([[np.cos(self.pose_f[2]), np.sin(self.pose_f[2])], 
                                  [-np.sin(self.pose_f[2]),  np.cos(self.pose_f[2])]])
                
                obs_radius = obstacle.radius
                obs_x_glob, obs_y_glob, obs_heading = obstacle.pose_f
                # Relative distance between obstacle and agent in agent's frame
                obs_x_ag, obs_y_ag = R_g2a @ np.array([obs_x_glob - self.pose_f[0], obs_y_glob - self.pose_f[1]])
                # Relative (magnitude and direction) velocity between obstacle and agent in global frame
                v_obs_x_glob = (obstacle.lin_vel_f * np.cos(obs_heading)) - (self.lin_vel_f * np.cos(self.pose_f[2]))
                v_obs_y_glob = (obstacle.lin_vel_f * np.sin(obs_heading)) - (self.lin_vel_f * np.sin(self.pose_f[2]))
                # Relative (magnitude and direction) velocity between obstacle and agent in agent's frame
                v_obs_x_ag, v_obs_y_ag = R_g2a @ np.array([v_obs_x_glob, v_obs_y_glob])
                # Predicted distance between obstacle and agent in agent's frame after one time step
                pred_obs_x_rel = obs_x_ag + v_obs_x_ag * dt
                pred_obs_y_rel = obs_y_ag + v_obs_y_ag * dt

                theta_rel = np.atan2(pred_obs_y_rel, pred_obs_x_rel) #(obs_heading - self.pose_f[2] + np.pi) % (2 * np.pi) - np.pi

                obst_meas.append([v_obs_x_ag / 1000, v_obs_y_ag / 1000, pred_obs_x_rel / 1000, pred_obs_y_rel / 1000, theta_rel, obs_radius])   # array for [i] object, TODO: Check for non-predictd relative positions performance

        return obst_meas

    def reset(self):
        self.time_meas = None
        self.prev_time_meas = None
        self.pose = None
        self.prev_pose = None
        self.lin_vel = None
        self._prev_lin_vel = 0
        self.ang_vel = None
        self.prev_ang_vel = 0
        self.lin_acc = None  
        self.prev_lin_acc = 0
        self.ang_acc = None
        self.prev_ang_acc = 0
        self.pose_f = None
        self.prev_pose_f = None
        self._yaw_unwrapped = None
        self._prev_yaw_raw = None
        self.lin_vel_f = 0.0
        self.ang_vel_f = 0.0
        self._prev_lin_vel_f = 0.0
        self._prev_ang_vel_f = 0.0

    def wrap_to_pi(self, a: float) -> float:
        # Wrap angle to [-pi, pi]
        return (a + np.pi) % (2 * np.pi) - np.pi
          
def check_init(jetbot_array):
    init_array = []
    for jetbot in jetbot_array:
        if jetbot.pose_f is not None:
            init_array.append(True)
        else:
            init_array.append(False)

    if all(init_array):
        return True
    else:
        return False

def camera_setup(width=1280, height=720, output=0, fps=100, exposure=-6):
    print("\nInitializing camera and detector...")
    # Initialize camera and detector

    cap = cv2.VideoCapture(output, cv2.CAP_DSHOW)   # switch to DirectShow

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)    # 1280 x 720
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    # Latency / buffering
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    # Lock exposure/focus (DSHOW + this camera usually respect these)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # often 0.25 = manual, 0.75 = auto (driver-dependent)
    # set a short exposure (value is camera/driver-dependent; try negative or small positive)
    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    cap.set(cv2.CAP_PROP_GAIN, 20)
    if not cap.isOpened():
        print('Failed to open camera')
        exit()

    return cap

class UDP():
    def __init__(self, Freq=60):
        self.PORT = 5005
        self.SEND_HZ = Freq
        self.period = 1.0 / self.SEND_HZ
        self.seq=0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 16)

        # seq(uint32), t_sent(double), left(float), right(float)
        self.PACK_FMT = "<Idff"
        self.PACK_SIZE = struct.calcsize(self.PACK_FMT)

    def Send(self, IP, left, right):
        t_sent = time.time()  # wall time so JetBot can compute age
        pkt = struct.pack(self.PACK_FMT, self.seq, t_sent, float(left), float(right))
        self.sock.sendto(pkt, (str(IP), self.PORT))
        self.seq += 1

    def Close(self, IP):
        print("\n[STOP] Sending stop command and exiting...")
        t_sent = time.time()
        pkt = struct.pack(self.PACK_FMT, self.seq, t_sent, 0.0, 0.0)
        try:
            self.sock.sendto(pkt, (str(IP), self.PORT))
        except OSError as e:
            print(f"[WARN] failed to send stop to {IP}: {e}")
    
    def Shutdown(self):
        try:
            self.sock.close()
        except Exception as e:
            print(f"[WARN] error closing UDP socket: {e}")
        self._closed = True

def rot_to_rpy(R):
    """
    Convert 3x3 rotation matrix R (numpy array) to roll, pitch, yaw
    using ZYX convention: R = Rz(yaw) * Ry(pitch) * Rx(roll).
    Returns (roll, pitch, yaw) in radians.
    Robust to numerical issues and handles gimbal-lock.
    """
    # clip for safety
    r20 = float(R[2, 0])
    r20 = max(-1.0, min(1.0, r20))
    pitch = math.asin(-r20)  # theta

    cos_pitch = math.cos(pitch)
    # if cos_pitch is near zero, we are close to gimbal lock
    if abs(cos_pitch) > 1e-6:
        roll = math.atan2(R[2, 1], R[2, 2])   # phi
        yaw  = math.atan2(R[1, 0], R[0, 0])   # psi
    else:
        # Gimbal lock: pitch ~= +/- pi/2
        # set roll = 0 and compute yaw from other elements
        roll = 0.0
        # yaw ambiguous; derive from R[0,1], R[1,1]
        yaw = math.atan2(-R[0, 1], R[1, 1])
    return roll, pitch, yaw