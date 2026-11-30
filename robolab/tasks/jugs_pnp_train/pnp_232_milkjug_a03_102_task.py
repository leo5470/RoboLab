# jugs_pnp training collection layout 102 (copied from single_pnp _00; only the scene differs).
# Scene: assets/scenes/simple_pnp/pnp_232_milkjug_a03_102.usda

from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_resting_in_container, pick_and_place
from robolab.core.task.task import Task


@configclass
class SimplePnp232MilkjugA03102Terminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(
        func=object_resting_in_container,
        params={
            "object": 'milkjug_a03',
            "container": "grey_bin",
            "gripper_name": "gripper",
            "exclude_contact_with": "table",
            "settle_time_s": 0.5,
            "linear_threshold": 0.05,
            "angular_threshold": 0.5,
            "position_tolerance": 0.001,
            "rotation_tolerance_deg": 0.5,
            "speed_source": "pose",
        },
    )


@dataclass
class SimplePnp232MilkjugA03102Task(Task):
    contact_object_list = ['milkjug_a03', "grey_bin", "table"]
    scene = import_scene("simple_pnp/pnp_232_milkjug_a03_102.usda", contact_object_list)
    terminations = SimplePnp232MilkjugA03102Terminations
    instruction = {
        "default": 'Pick up the milk jug and place it in the grey bin.',
        "vague": 'Put the item in the bin.',
        "specific": 'Grasp the milk jug from the tabletop and release it inside the grey bin.',
    }
    episode_length_s: int = 50
    attributes = ["semantics"]
    subtasks = [
        pick_and_place(
            object=['milkjug_a03'],
            container="grey_bin",
            logical="all",
            score=1.0,
            placement_func=object_resting_in_container,
            placement_params={
                "exclude_contact_with": "table",
                "settle_time_s": 0.5,
                "linear_threshold": 0.05,
                "angular_threshold": 0.5,
                "position_tolerance": 0.001,
                "rotation_tolerance_deg": 0.5,
                "speed_source": "pose",
            },
        )
    ]
