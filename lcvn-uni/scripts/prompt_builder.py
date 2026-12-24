from typing import Tuple


def build_instruction_prompt(
    instruction_str: str,
    current_action_str: str,
    dxy_range: Tuple[float, float] = (-2.46, 2.46),
    dyaw_range: Tuple[float, float] = (-3.15, 3.15),
) -> str:
    return (
        "Task: Integrated Navigation Prediction (Action and Observation from Instruction)\n"
        "Description: Based on the starting first-person observation, previous first-person observation, current first-person observation, the current (last executed) ego-frame action, and a given navigation instruction, perform an integrated prediction of the next navigation step. This involves reasoning about the optimal ego-frame action to follow the instruction and simultaneously visualizing the resulting first-person view as a single, seamless process where the action directly causes the visual change.\n\n"
        "1. If the instruction is completed or the goal is reached, output the command 'Stop'. Otherwise, define the move in the agent's current ego-centric SE(2) frame using three components:\n"
        "    - dx: forward/backward displacement along the agent's current facing direction (positive = forward, negative = backward),\n"
        "    - dy: lateral displacement perpendicular to the agent's current facing direction (positive = left / +90 deg counter-clockwise, negative = right),\n"
        "    - dyaw: change in heading angle in radians (positive = left / counter-clockwise, negative = right / clockwise).\n"
        "2. All components are discretized into bin tokens: for example,\n"
        "    - `dx pos bin 02`: dx = +0.02 meters (forward),\n"
        "    - `dy neg bin 23`: dy = -0.23 meters (right),\n"
        "    - `dyaw pos bin 26`: counterclockwise rotation of +0.26 radians (left).\n"
        "3. Spatial Interpretation: Understanding these ego-frame values is key to predicting the next image.\n"
        "    - [dx, dy] moves the agent relative to its current heading (+dx forward, +dy left) — larger magnitudes indicate greater positional shift, leading to larger visual changes.\n"
        "    - dyaw controls the agent's rotation (change in heading). A positive dyaw indicates a left turn (counter-clockwise), while a negative dyaw indicates a right turn (clockwise).\n"
        "4. Value Ranges: The numeric values for the move components fall within these global ranges:\n"
        f"    - Range of dx, dy: [{dxy_range[0]:.2f}, {dxy_range[1]:.2f}]\n"
        f"    - Range of dyaw: [{dyaw_range[0]:.2f}, {dyaw_range[1]:.2f}]\n\n"
        "Inputs:\n"
        "- Start Observation: <image>\n"
        "- Previous Observation: <image>\n"
        "- Current Observation: <image>\n"
        f"- Current Action: {current_action_str}\n"
        f"Instruction: {instruction_str}.\n\n"
        "Required Output Format:\n"
        "Your output must contain the action text first, and then be IMMEDIATELY followed by the predicted image itself.\n"
        "Example of the TEXT PART: 'Move by dx: <dx_pos_bin_10>, dy: <dy_pos_bin_00>, dyaw: <dyaw_pos_bin_05>'"
    )
