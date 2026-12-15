-- 003: blocking indexes. Each index serves exactly one candidate-retrieval query in
-- pm/store.py (PgStore.candidates); docs/query_plans.md has EXPLAIN ANALYZE before/after.
-- pass sdxlast_year : WHERE last_sdx = $1 AND dob_year = $2
CREATE INDEX IF NOT EXISTS ix_sr_sdx_year   ON source_record (last_sdx, dob_year);
-- pass dob_finit    : WHERE dob = $1 AND left(first_norm,1) = $2
CREATE INDEX IF NOT EXISTS ix_sr_dob_finit  ON source_record (dob, (left(first_norm, 1)));
-- pass phone7       : WHERE right(phone_norm,7) = $1
CREATE INDEX IF NOT EXISTS ix_sr_phone7     ON source_record ((right(phone_norm, 7))) WHERE phone_norm <> '';
-- pass ins4         : WHERE right(ins_digits,4) = $1
CREATE INDEX IF NOT EXISTS ix_sr_ins4       ON source_record ((right(ins_digits, 4))) WHERE length(ins_digits) >= 4;
-- pass addr         : WHERE house_no = $1 AND street_name = $2
CREATE INDEX IF NOT EXISTS ix_sr_addr       ON source_record (house_no, street_name) WHERE house_no <> '';
-- pass name_phon    : WHERE first_sdx = $1 AND last_sdx = $2
CREATE INDEX IF NOT EXISTS ix_sr_name_phon  ON source_record (first_sdx, last_sdx);
-- fuzzy name search (typo'd names with unusable DOB): name_norm % $1
CREATE INDEX IF NOT EXISTS ix_sr_name_trgm  ON source_record USING gin (name_norm gin_trgm_ops);
-- link-table lookups
CREATE INDEX IF NOT EXISTS ix_re_entity     ON record_entity (entity_id);
CREATE INDEX IF NOT EXISTS ix_rq_pending    ON review_queue (created_at) WHERE status = 'pending';
-- pass swapname_year: WHERE LEAST(first_sdx,last_sdx)=$1 AND GREATEST(first_sdx,last_sdx)=$2 AND dob_year=$3
CREATE INDEX IF NOT EXISTS ix_sr_swapname   ON source_record ((LEAST(first_sdx, last_sdx)), (GREATEST(first_sdx, last_sdx)), dob_year);
-- pass lastcanon_dobmd: WHERE last_sdx=$1 AND extract(month from dob)=$2 AND extract(day from dob)=$3
CREATE INDEX IF NOT EXISTS ix_sr_last_md    ON source_record (last_sdx, (extract(month FROM dob)::int), (extract(day FROM dob)::int)) WHERE dob IS NOT NULL;
