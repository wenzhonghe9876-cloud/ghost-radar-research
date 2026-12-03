"""Epoch-boundary position-loss scheduling; validation is never backpropagated."""


class PositionWeightPolicy:
    def __init__(self, kind, baseline, tolerance=0.005, stall_delta_m=0.02,
                 maximum=4.0, step=0.5):
        if kind not in ('original', 'fixed2', 'fixed4', 'feedback'):
            raise ValueError(kind)
        if baseline['all_true_position_rmse_m'] is None:
            raise ValueError('Validation has no true candidates for position scheduling')
        if not 0 <= tolerance < 1 or stall_delta_m < 0 or maximum < 2 or step <= 0:
            raise ValueError('Invalid weight-policy parameters')
        self.kind = kind
        self.baseline = {k: baseline[k] for k in ('all_true_position_rmse_m', 'point_recall', 'point_f1')}
        self.tolerance = tolerance
        self.stall_delta_m = stall_delta_m
        self.maximum = maximum
        self.step = step
        self.weight = {'original': 1., 'fixed2': 2., 'fixed4': 4., 'feedback': 1.}[kind]
        self.best_qualified_rmse = float(baseline['all_true_position_rmse_m'])
        self.stalled = 0

    def qualified(self, metrics):
        return (metrics['all_true_position_rmse_m'] is not None and
                metrics['point_recall'] >= self.baseline['point_recall'] - self.tolerance and
                metrics['point_f1'] >= self.baseline['point_f1'] - self.tolerance)

    def advance(self, completed_epoch, metrics):
        """Return a reason; weight changes apply to the *next* epoch only."""
        if self.kind != 'feedback':
            return 'fixed'
        if not self.qualified(metrics):
            self.stalled = 0
            self.weight = max(1., self.weight - self.step)
            return 'classification_guard'
        improvement = self.best_qualified_rmse - metrics['all_true_position_rmse_m']
        self.best_qualified_rmse = min(self.best_qualified_rmse, metrics['all_true_position_rmse_m'])
        self.stalled = self.stalled + 1 if improvement < self.stall_delta_m else 0
        if completed_epoch == 0:
            self.weight = min(self.maximum, 2.)
            return 'warm_start'
        if self.stalled >= 2:
            self.weight = min(self.maximum, self.weight + self.step)
            self.stalled = 0
            return 'position_stall'
        return 'hold'

    def state_dict(self):
        return dict(kind=self.kind, baseline=self.baseline, tolerance=self.tolerance,
                    stall_delta_m=self.stall_delta_m, maximum=self.maximum, step=self.step,
                    weight=self.weight, best_qualified_rmse=self.best_qualified_rmse,
                    stalled=self.stalled)

    @classmethod
    def from_state_dict(cls, state):
        obj = cls(state['kind'], state['baseline'], state['tolerance'],
                  state['stall_delta_m'], state['maximum'], state['step'])
        obj.weight = state['weight']
        obj.best_qualified_rmse = state['best_qualified_rmse']
        obj.stalled = state['stalled']
        return obj
