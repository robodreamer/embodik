"""Chunk and stream consumer for timestamped task-space setpoints.

This module is additive. It interpolates ``SetpointChunk`` samples at the
control rate and returns pose targets that ``IK.step`` already accepts.
Expired chunks are held and then decayed to a safe hold. The consumer never
extrapolates past the last knot or past ``t_valid``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .actions import ActionSpace, decode_action
from .easy import as_homogeneous
from .transforms import Rotation

__all__ = [
    "SetpointChunk",
    "TargetStream",
    "interpolate_pose",
]


def _homogeneous(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = np.asarray(rotation, dtype=float).reshape(3, 3)
    matrix[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return matrix


def interpolate_pose(pose_a: Any, pose_b: Any, alpha: float) -> np.ndarray:
    """Linear position interpolation and SO(3) SLERP between two poses."""

    start = as_homogeneous(pose_a)
    goal = as_homogeneous(pose_b)
    weight = float(np.clip(alpha, 0.0, 1.0))
    translation = (1.0 - weight) * start[:3, 3] + weight * goal[:3, 3]
    relative = start[:3, :3].T @ goal[:3, :3]
    rotvec = np.asarray(Rotation(relative).as_rotvec(), dtype=float)
    rotation = start[:3, :3] @ np.asarray(
        Rotation.from_rotvec(weight * rotvec).as_matrix(), dtype=float
    )
    return _homogeneous(rotation, translation)


def _slerp_limit(current_R: np.ndarray, desired_R: np.ndarray, max_angle: float) -> np.ndarray:
    relative = current_R.T @ desired_R
    rotvec = np.asarray(Rotation(relative).as_rotvec(), dtype=float)
    angle = float(np.linalg.norm(rotvec))
    if angle > max_angle > 0.0 and angle > 1e-12:
        rotvec = (max_angle / angle) * rotvec
    return current_R @ np.asarray(Rotation.from_rotvec(rotvec).as_matrix(), dtype=float)


@dataclass
class SetpointChunk:
    """One timestamped task-space chunk from a policy, teleop, or planner.

    ``poses`` maps a task or frame name to an ``(H, 4, 4)`` array of absolute
    poses, or to packed action rows when ``action_space`` is set. ``frame`` is
    required and names the pose frame. ``seq`` is a monotonically increasing
    chunk index. ``t_valid`` is the deadline after which the chunk is expired.
    """

    seq: int
    timestamps: np.ndarray
    poses: dict[str, np.ndarray]
    frame: str
    t_valid: float
    t_issued: float | None = None
    action_space: ActionSpace | None = None
    anchor_poses: dict[str, Any] | None = None
    protected_prefix: int = 0

    def __post_init__(self) -> None:
        self.seq = int(self.seq)
        if self.seq < 0:
            raise ValueError("seq must be nonnegative")
        if not str(self.frame).strip():
            raise ValueError("SetpointChunk.frame is required")
        self.frame = str(self.frame)
        stamps = np.asarray(self.timestamps, dtype=float).reshape(-1)
        if stamps.size == 0:
            raise ValueError("timestamps must contain at least one sample")
        if not np.all(np.isfinite(stamps)):
            raise ValueError("timestamps must be finite")
        if np.any(np.diff(stamps) < 0.0):
            raise ValueError("timestamps must be nondecreasing")
        self.timestamps = stamps
        self.t_valid = float(self.t_valid)
        if not np.isfinite(self.t_valid):
            raise ValueError("t_valid must be finite")
        if self.t_issued is None:
            self.t_issued = float(stamps[0])
        else:
            self.t_issued = float(self.t_issued)
        decoded: dict[str, np.ndarray] = {}
        horizon = int(stamps.size)
        for name, values in dict(self.poses).items():
            decoded[str(name)] = self._decode_rows(str(name), values, horizon)
        if not decoded:
            raise ValueError("poses must contain at least one frame")
        self.poses = decoded
        self.protected_prefix = int(self.protected_prefix)
        if self.protected_prefix < 0:
            raise ValueError("protected_prefix must be nonnegative")

    def _decode_rows(self, name: str, values: Any, horizon: int) -> np.ndarray:
        array = np.asarray(values, dtype=float)
        if array.ndim == 3 and array.shape[1:] == (4, 4):
            rows = array
        elif array.ndim == 2 and array.shape[1] == 16:
            rows = array.reshape(array.shape[0], 4, 4)
        elif self.action_space is not None:
            if array.ndim == 1:
                array = array.reshape(1, -1)
            if array.ndim != 2:
                raise ValueError(f"packed actions for {name!r} must be 1D or 2D")
            decoded_rows = []
            current = None
            if self.anchor_poses is not None:
                current = {
                    name: self.anchor_poses.get(name, next(iter(self.anchor_poses.values())))
                }
            space = self.action_space
            for row in array:
                targets = decode_action(space, row, current=current)
                decoded_rows.append(as_homogeneous(targets[space.task]))
            rows = np.stack(decoded_rows, axis=0)
        elif array.ndim == 2 and array.shape == (4, 4) and horizon == 1:
            rows = array.reshape(1, 4, 4)
        else:
            raise ValueError(f"poses[{name!r}] must have shape (H, 4, 4); got {array.shape}")
        if rows.shape[0] != horizon:
            raise ValueError(
                f"poses[{name!r}] horizon {rows.shape[0]} does not match " f"{horizon} timestamps"
            )
        if not np.all(np.isfinite(rows)):
            raise ValueError(f"poses[{name!r}] must be finite")
        return np.asarray(rows, dtype=float)

    @classmethod
    def from_samples(
        cls,
        poses: Mapping[str, Any],
        *,
        seq: int,
        t_start: float,
        dt_chunk: float,
        frame: str,
        t_valid: float | None = None,
        action_space: ActionSpace | None = None,
        anchor_poses: Mapping[str, Any] | None = None,
        protected_prefix: int = 0,
    ) -> SetpointChunk:
        """Build a chunk from evenly spaced samples starting at ``t_start``."""

        first = next(iter(poses.values()))
        array = np.asarray(first, dtype=float)
        horizon = 1 if array.shape == (4, 4) else int(array.shape[0])
        if dt_chunk <= 0.0:
            raise ValueError("dt_chunk must be positive")
        timestamps = float(t_start) + dt_chunk * np.arange(horizon, dtype=float)
        deadline = float(timestamps[-1] if t_valid is None else t_valid)
        return cls(
            seq=seq,
            timestamps=timestamps,
            poses=dict(poses),
            frame=frame,
            t_valid=deadline,
            t_issued=float(t_start),
            action_space=action_space,
            anchor_poses=None if anchor_poses is None else dict(anchor_poses),
            protected_prefix=protected_prefix,
        )


@dataclass
class _KnotTrack:
    timestamps: np.ndarray
    poses: np.ndarray


class TargetStream:
    """Asynchronous chunk buffer sampled at the control rate.

    Chunks may arrive at 5-50 Hz. ``sample(t)`` interpolates at the caller's
    control tick (typically 50-200 Hz). A newer chunk can replace only the
    uncommitted tail after ``protected_prefix`` steps.
    """

    def __init__(
        self,
        frames: Sequence[str],
        *,
        interp: str = "se3",
        max_speed: float | None = None,
        max_angular_speed: float | None = None,
        filter: str = "none",
        lowpass_hz: float = 10.0,
        stale_after: float = 0.2,
        hold_s: float = 0.05,
        decay_s: float = 0.2,
        control_dt: float = 0.01,
        safe_hold: Mapping[str, Any] | None = None,
    ) -> None:
        if not frames:
            raise ValueError("frames must contain at least one name")
        if interp not in {"se3", "hold"}:
            raise ValueError("interp must be 'se3' or 'hold'")
        if filter not in {"none", "slew", "lowpass"}:
            raise ValueError("filter must be 'none', 'slew', or 'lowpass'")
        self.frames = [str(name) for name in frames]
        self.interp = interp
        self.max_speed = None if max_speed is None else float(max_speed)
        self.max_angular_speed = None if max_angular_speed is None else float(max_angular_speed)
        self.filter = filter
        self.lowpass_hz = float(lowpass_hz)
        self.stale_after = float(stale_after)
        self.hold_s = float(hold_s)
        self.decay_s = float(decay_s)
        self.control_dt = float(control_dt)
        self.safe_hold = (
            None
            if safe_hold is None
            else {str(key): as_homogeneous(value) for key, value in safe_hold.items()}
        )
        self._tracks: dict[str, _KnotTrack] = {}
        self._last_seq = -1
        self._last_chunk_frame: str | None = None
        self._t_valid: float | None = None
        self._filtered: dict[str, np.ndarray] = {}
        self._last_sample_t: float | None = None
        self._expired_since: float | None = None
        self.last_status: str = "empty"

    def push_chunk(
        self,
        chunk: SetpointChunk | Mapping[str, Any],
        *,
        t_start: float | None = None,
        dt_chunk: float | None = None,
        now: float | None = None,
    ) -> None:
        """Insert a chunk, replacing only the uncommitted tail when splicing."""

        parsed = self._coerce_chunk(chunk, t_start=t_start, dt_chunk=dt_chunk)
        if parsed.seq < self._last_seq:
            raise ValueError(
                f"chunk seq {parsed.seq} is older than last accepted seq {self._last_seq}"
            )
        splice_t = None if now is None else float(now)
        prefix = parsed.protected_prefix
        if splice_t is not None and prefix > 0:
            commit_until = splice_t + prefix * self.control_dt
        else:
            commit_until = splice_t

        for name in self.frames:
            if name not in parsed.poses:
                raise KeyError(f"chunk is missing frame {name!r}")
            incoming = _KnotTrack(parsed.timestamps.copy(), parsed.poses[name].copy())
            if commit_until is None or name not in self._tracks:
                self._tracks[name] = incoming
                continue
            self._tracks[name] = _splice_tracks(
                self._tracks[name], incoming, commit_until=float(commit_until)
            )
        self._last_seq = parsed.seq
        self._last_chunk_frame = parsed.frame
        self._t_valid = float(parsed.t_valid)
        self._expired_since = None
        self.last_status = "tracking"

    def sample(self, t: float) -> dict[str, np.ndarray]:
        """Return interpolated pose targets for time ``t``. Never extrapolates."""

        now = float(t)
        if not self._tracks:
            self.last_status = "empty"
            return {}

        expired = self._is_expired(now)
        targets: dict[str, np.ndarray] = {}
        for name in self.frames:
            raw = self._sample_track(self._tracks[name], now, expired=expired)
            if expired:
                raw = self._hold_then_decay(name, raw, now)
            targets[name] = self._apply_filter(name, raw, now)
        self._last_sample_t = now
        if expired:
            self.last_status = "safe_hold" if self._decay_alpha(now) >= 1.0 - 1e-12 else "holding"
        else:
            self.last_status = "tracking"
        return targets

    def _coerce_chunk(
        self,
        chunk: SetpointChunk | Mapping[str, Any],
        *,
        t_start: float | None,
        dt_chunk: float | None,
    ) -> SetpointChunk:
        if isinstance(chunk, SetpointChunk):
            return chunk
        if t_start is None or dt_chunk is None:
            raise ValueError("mapping chunks require t_start and dt_chunk")
        poses = dict(chunk)
        seq = int(poses.pop("seq", self._last_seq + 1))
        frame = str(poses.pop("frame", "base"))
        t_valid = poses.pop("t_valid", None)
        protected_prefix = int(poses.pop("protected_prefix", 0))
        return SetpointChunk.from_samples(
            poses,
            seq=seq,
            t_start=float(t_start),
            dt_chunk=float(dt_chunk),
            frame=frame,
            t_valid=None if t_valid is None else float(t_valid),
            protected_prefix=protected_prefix,
        )

    def _is_expired(self, now: float) -> bool:
        last_knot = max(float(track.timestamps[-1]) for track in self._tracks.values())
        deadline = last_knot + self.stale_after
        if self._t_valid is not None:
            deadline = min(deadline, float(self._t_valid))
        # Never extrapolate: past the last knot the stream holds even before
        # the stale timer, then expires once the deadline is crossed.
        if now > deadline + 1e-12:
            if self._expired_since is None:
                self._expired_since = deadline
            return True
        return False

    def _sample_track(self, track: _KnotTrack, now: float, *, expired: bool) -> np.ndarray:
        stamps = track.timestamps
        poses = track.poses
        if now <= float(stamps[0]):
            return poses[0].copy()
        if now >= float(stamps[-1]) or expired:
            return poses[-1].copy()
        index = int(np.searchsorted(stamps, now, side="right") - 1)
        index = min(max(index, 0), len(stamps) - 2)
        t0 = float(stamps[index])
        t1 = float(stamps[index + 1])
        if self.interp == "hold" or t1 <= t0:
            return poses[index].copy()
        alpha = (now - t0) / (t1 - t0)
        return interpolate_pose(poses[index], poses[index + 1], alpha)

    def _decay_alpha(self, now: float) -> float:
        if self._expired_since is None:
            return 0.0
        elapsed = now - float(self._expired_since)
        if elapsed <= self.hold_s:
            return 0.0
        if self.decay_s <= 0.0:
            return 1.0
        return float(np.clip((elapsed - self.hold_s) / self.decay_s, 0.0, 1.0))

    def _hold_then_decay(self, name: str, held: np.ndarray, now: float) -> np.ndarray:
        alpha = self._decay_alpha(now)
        if alpha <= 0.0 or self.safe_hold is None or name not in self.safe_hold:
            return held
        return interpolate_pose(held, self.safe_hold[name], alpha)

    def _apply_filter(self, name: str, target: np.ndarray, now: float) -> np.ndarray:
        previous = self._filtered.get(name)
        dt = self.control_dt
        if self._last_sample_t is not None:
            dt = max(now - float(self._last_sample_t), 1e-9)
        if previous is None or self.filter == "none":
            self._filtered[name] = target.copy()
            return target.copy()
        if self.filter == "lowpass":
            tau = 1.0 / max(2.0 * np.pi * self.lowpass_hz, 1e-9)
            alpha = float(dt / (tau + dt))
            filtered = interpolate_pose(previous, target, alpha)
            self._filtered[name] = filtered
            return filtered.copy()
        # Slew-rate limit translation and rotation independently.
        filtered = previous.copy()
        delta = target[:3, 3] - previous[:3, 3]
        distance = float(np.linalg.norm(delta))
        max_step = None if self.max_speed is None else self.max_speed * dt
        if max_step is not None and distance > max_step > 0.0 and distance > 1e-12:
            filtered[:3, 3] = previous[:3, 3] + (max_step / distance) * delta
        else:
            filtered[:3, 3] = target[:3, 3]
        max_angle = None if self.max_angular_speed is None else self.max_angular_speed * dt
        if max_angle is None:
            filtered[:3, :3] = target[:3, :3]
        else:
            filtered[:3, :3] = _slerp_limit(previous[:3, :3], target[:3, :3], max_angle)
        self._filtered[name] = filtered
        return filtered.copy()


def _splice_tracks(current: _KnotTrack, incoming: _KnotTrack, *, commit_until: float) -> _KnotTrack:
    keep = current.timestamps < commit_until - 1e-12
    if not np.any(keep):
        return incoming
    prefix_t = current.timestamps[keep]
    prefix_p = current.poses[keep]
    tail = incoming.timestamps >= commit_until - 1e-12
    if not np.any(tail):
        return _KnotTrack(prefix_t, prefix_p)
    stamps = np.concatenate([prefix_t, incoming.timestamps[tail]])
    poses = np.concatenate([prefix_p, incoming.poses[tail]], axis=0)
    order = np.argsort(stamps, kind="mergesort")
    return _KnotTrack(stamps[order], poses[order])
