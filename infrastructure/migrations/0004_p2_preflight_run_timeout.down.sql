DROP INDEX IF EXISTS public.idx_p2_quality_running_activity;
ALTER TABLE public.data_quality_runs
    DROP COLUMN IF EXISTS failure_reason,
    DROP COLUMN IF EXISTS last_activity_at;
