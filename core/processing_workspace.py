"""Small immutable workspace adapter; recipes, not audio buffers, form history.

Defaults retain at most 20 undo/redo revisions in total and allow 100 active
steps, bounding recipe metadata. Pipeline buffer budgets remain unchanged.
Only the current pipeline and current download/listening buffers are retained.
All proposals, including export preparation, finish before a new state is returned.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .audio_processing import AudioExport, ProcessingOperation, prepare_audio_export
from .processing_pipeline import PipelineError, ProcessingPipeline, ProcessingStep, ResourceLimits

Recipe = tuple[ProcessingStep, ...]


@dataclass(frozen=True)
class ProcessingWorkspace:
    pipeline: ProcessingPipeline
    export: AudioExport
    undo_recipes: tuple[Recipe, ...] = ()
    redo_recipes: tuple[Recipe, ...] = ()
    max_history: int = 20
    max_steps: int = 100
    normalize_export: bool = False

    @classmethod
    def create(cls, samples: np.ndarray, sample_rate: int, *, source_id: str,
               max_history: int = 20, max_steps: int = 100,
               limits: ResourceLimits | None = None) -> ProcessingWorkspace:
        for name, value in (("max_history", max_history), ("max_steps", max_steps)):
            if type(value) is not int or value < 1:
                raise PipelineError(f"{name} must be a positive integer.")
        pipeline = ProcessingPipeline.from_samples(samples, sample_rate,
                                                    source_id=source_id, limits=limits)
        exported = prepare_audio_export(pipeline.final.samples, pipeline.final.sample_rate)
        return cls(pipeline, exported, max_history=max_history, max_steps=max_steps)

    def _commit(self, pipeline: ProcessingPipeline, undo: tuple[Recipe, ...],
                redo: tuple[Recipe, ...]) -> ProcessingWorkspace:
        exported = prepare_audio_export(pipeline.final.samples, pipeline.final.sample_rate,
                                        peak_normalize=self.normalize_export)
        return replace(self, pipeline=pipeline, export=exported,
                       undo_recipes=tuple(undo), redo_recipes=tuple(redo))

    def _record(self, pipeline: ProcessingPipeline) -> ProcessingWorkspace:
        if pipeline.revision_id == self.pipeline.revision_id:
            return self
        return self._commit(pipeline,
                            (*self.undo_recipes, self.pipeline.steps)[-self.max_history:], ())

    def append(self, operation: ProcessingOperation | str, **parameters: Any) -> ProcessingWorkspace:
        if len(self.pipeline.steps) >= self.max_steps:
            raise PipelineError(f"Workspace limit is {self.max_steps} active steps; remove a step first.")
        return self._record(self.pipeline.append(operation, **parameters))

    def edit(self, step_id: str, **parameters: Any) -> ProcessingWorkspace:
        return self._record(self.pipeline.edit(step_id, **parameters))

    def remove(self, step_id: str) -> ProcessingWorkspace:
        return self._record(self.pipeline.remove(step_id))

    def reset(self) -> ProcessingWorkspace:
        return self._record(self.pipeline.reset())

    def undo(self) -> ProcessingWorkspace:
        if not self.undo_recipes:
            return self
        pipeline = self.pipeline.recompute(self.undo_recipes[-1])
        return self._commit(pipeline, self.undo_recipes[:-1],
                            (*self.redo_recipes, self.pipeline.steps))

    def redo(self) -> ProcessingWorkspace:
        if not self.redo_recipes:
            return self
        pipeline = self.pipeline.recompute(self.redo_recipes[-1])
        return self._commit(pipeline, (*self.undo_recipes, self.pipeline.steps),
                            self.redo_recipes[:-1])

    def set_export_normalization(self, enabled: bool) -> ProcessingWorkspace:
        if enabled == self.normalize_export:
            return self
        exported = prepare_audio_export(self.pipeline.final.samples,
                                        self.pipeline.final.sample_rate,
                                        peak_normalize=enabled)
        return replace(self, normalize_export=enabled, export=exported)
