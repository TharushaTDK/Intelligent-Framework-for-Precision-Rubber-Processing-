/** Groups finished batches by smokehouse. Pure TypeScript (testable in node). */
import type { SmokehouseDashboardBatch } from '../../types/smokehouse';

export interface CompletedSmokehouse {
  smokehouseId: string;
  /** Finished (completed or cancelled) batches, latest ended first. */
  batches: SmokehouseDashboardBatch[];
  /** Codes of batches still running; the smokehouse cannot be deleted then. */
  running: string[];
  lastEndedAt: string | null;
}

const endTime = (batch: SmokehouseDashboardBatch) => new Date(batch.ended_at ?? batch.started_at).getTime();

/** Every smokehouse with at least one finished batch, latest activity first. */
export function groupCompletedSmokehouses(all: SmokehouseDashboardBatch[]): CompletedSmokehouse[] {
  const ids = [...new Set(all.filter((item) => item.status !== 'active').map((item) => item.smokehouse_id))];
  return ids
    .map((smokehouseId) => {
      const own = all.filter((item) => item.smokehouse_id === smokehouseId);
      const batches = own.filter((item) => item.status !== 'active').sort((a, b) => endTime(b) - endTime(a));
      return {
        smokehouseId,
        batches,
        running: own.filter((item) => item.status === 'active').map((item) => item.batch_code),
        lastEndedAt: batches[0].ended_at,
      };
    })
    .sort((a, b) => endTime(b.batches[0]) - endTime(a.batches[0]));
}
