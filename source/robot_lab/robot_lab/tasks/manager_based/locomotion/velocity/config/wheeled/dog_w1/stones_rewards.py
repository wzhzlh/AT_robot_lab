from functools import wraps

from .rewards import PhaseContactReward


class FlatPhaseContact(PhaseContactReward):
    @wraps(PhaseContactReward.__call__)
    def __call__(self, env, **kwargs):
        return super().__call__(env, **kwargs) * env.command_manager.get_term("base_velocity").flat
