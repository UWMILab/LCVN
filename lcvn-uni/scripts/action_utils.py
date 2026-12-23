import math
import re

# ===================================================================
# 1. Action Range Constants
# ===================================================================
DATASET_RANGES = {
    "tartan_drive": {
        "dxy": [-2.05, 2.05],
        "dyaw": [-0.17, 0.17]
    },
    "recon": {
        "dxy": [-2.46, 2.46],
        "dyaw": [-1.87, 1.87]
    },
    "scand": {
        "dxy": [-0.7879, 0.8518],
        "dyaw": [-0.48, 0.48]
    },
    "sacson": {
        "dxy": [-1.35, 1.35],
        "dyaw": [-2.82, 2.82]
    },
    "stanford": {
        "dxy": [-0.18, 0.18],
        "dyaw": [-0.63, 0.63]
    },
    "lcvn": {
        "dxy": [-2.46, 2.46],
        "dyaw": [-3.15, 3.15]
    }
}
DEFAULT_RANGES = {"dxy": [-2.46, 2.46], "dyaw": [-3.15, 3.15]}


def wrap_angle_rad(angle: float) -> float:
    """Wrap an angle in radians to [-pi, pi]."""
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def get_dataset_ranges_by_path(image_path):
    path_parts = image_path.replace("\\", "/").split('/')
    for name, ranges in DATASET_RANGES.items():
        if name != "lcvn" and name in path_parts[:-1]:
            return ranges

    if len(path_parts) >= 2:
        traj_id = path_parts[-2]

        if traj_id.startswith("jackal_"):
            return DATASET_RANGES["recon"]
        elif traj_id.startswith("random_mdps_"):
            return DATASET_RANGES["scand"]
        elif traj_id.startswith(("Jan-", "Feb-", "Mar-", "Apr-", "May-", "Jun-",
                                 "Jul-", "Aug-", "Sep-", "Oct-", "Nov-", "Dec-")):
            return DATASET_RANGES["sacson"]
        elif traj_id.startswith("no") or traj_id.startswith("sim"):
            return DATASET_RANGES["stanford"]

    return DATASET_RANGES["lcvn"]


# ===================================================================
# 2. Action Calculation & Coordinate Transform Utilities (Track 1 SE(2))
# ===================================================================
def world_to_ego_delta(delta_world, yaw: float):
    """Convert world-frame [dX, dY, dyaw] to Track 1 ego-frame [dx, dy, dyaw].

    Track 1 SE(2) convention:
      +dx: forward along current heading `yaw`
      +dy: lateral left (+90 deg CCW)
      +dyaw: counter-clockwise heading change wrapped to [-pi, pi]
    """
    dx_w = float(delta_world[0])
    dy_w = float(delta_world[1])
    dyaw = wrap_angle_rad(float(delta_world[2]))
    cos_y = math.cos(float(yaw))
    sin_y = math.sin(float(yaw))
    dx_ego = cos_y * dx_w + sin_y * dy_w
    dy_ego = -sin_y * dx_w + cos_y * dy_w
    return [float(dx_ego), float(dy_ego), float(dyaw)]


def ego_to_world_delta(delta_ego, yaw: float):
    """Convert Track 1 ego-frame [dx, dy, dyaw] at heading `yaw` to world-frame [dX, dY, dyaw]."""
    dx_ego = float(delta_ego[0])
    dy_ego = float(delta_ego[1])
    dyaw = wrap_angle_rad(float(delta_ego[2]))
    cos_y = math.cos(float(yaw))
    sin_y = math.sin(float(yaw))
    dx_w = cos_y * dx_ego - sin_y * dy_ego
    dy_w = sin_y * dx_ego + cos_y * dy_ego
    return [float(dx_w), float(dy_w), float(dyaw)]


def calculate_action_delta(current_pos_yaw, next_pos_yaw):
    """Calculates the Track 1 SE(2) ego-frame [dx, dy, dyaw] action vector between two world poses."""
    delta_x_world = float(next_pos_yaw[0]) - float(current_pos_yaw[0])
    delta_y_world = float(next_pos_yaw[1]) - float(current_pos_yaw[1])
    delta_yaw = wrap_angle_rad(float(next_pos_yaw[2]) - float(current_pos_yaw[2]))
    return world_to_ego_delta(
        [delta_x_world, delta_y_world, delta_yaw],
        float(current_pos_yaw[2]),
    )


# ===================================================================
# 3. Action Tokenization Toolkit (Encoder, Decoder, Generator)
# ===================================================================
def action_to_text(
    action,
    bin_width=0.01,
    epsilon=1e-5,
    dxy_range=(-2.46, 2.46),
    dyaw_range=(-3.15, 3.15),
):
    """Encodes a numerical action vector [dx, dy, dyaw] into a token string."""
    if isinstance(action, str):
        return action

    def _clamp(val, bounds):
        return max(float(bounds[0]), min(float(bounds[1]), float(val)))

    def to_bin_token(val, prefix):
        token_prefix = f"<{prefix}_pos_bin" if val >= 0 else f"<{prefix}_neg_bin"
        idx = int(math.floor(abs(val) / bin_width))
        return f"{token_prefix}_{idx:02d}>"

    dx = _clamp(action[0], dxy_range)
    dy = _clamp(action[1], dxy_range)
    dyaw = _clamp(wrap_angle_rad(action[2]), dyaw_range)

    dx_token = to_bin_token(dx, "dx")
    dy_token = to_bin_token(dy, "dy")
    dyaw_token = to_bin_token(dyaw, "dyaw")

    return f"Move by dx: {dx_token}, dy: {dy_token}, dyaw: {dyaw_token}"


def generate_bin_tokens(prefix, vmin, vmax, step):
    """
    Generates positive, negative, and a zero token.
    """
    tokens = []

    if vmax >= 0:
        nbins_pos = int(math.floor(vmax / step))
        tokens += [f"<{prefix}_pos_bin_{i:02d}>" for i in range(0, nbins_pos + 1)]

    if vmin < 0:
        nbins_neg = int(math.floor(abs(vmin) / step))
        tokens += [f"<{prefix}_neg_bin_{i:02d}>" for i in range(0, nbins_neg + 1)]

    return tokens


def extract_bin_values(token_str, prefix, step_val):
    pos_match = re.search(rf"<{prefix}_pos_bin_(\d+)>", token_str)
    neg_match = re.search(rf"<{prefix}_neg_bin_(\d+)>", token_str)

    if pos_match:
        return round(int(pos_match.group(1)) * step_val, 4)
    elif neg_match:
        return round(-int(neg_match.group(1)) * step_val, 4)
    else:
        return 0.0
