-- 002 (kickoff change): a fifth source and one extra field (e-mail), applied to a
-- populated database with plain ALTERs. No table rewrite of the data, no new tables.
ALTER TABLE source_record DROP CONSTRAINT IF EXISTS source_record_source_check;
ALTER TABLE source_record ADD CONSTRAINT source_record_source_check CHECK (source BETWEEN 1 AND 5);
ALTER TABLE source_record ADD COLUMN IF NOT EXISTS email_norm text NOT NULL DEFAULT ''
    CHECK (email_norm ~ '^([^@ ]+@[^@ ]+\.[^@ ]+)?$');
-- new query pattern "find records by e-mail": partial index keeps it tiny (only source 5 has e-mail)
CREATE INDEX IF NOT EXISTS ix_source_record_email ON source_record (email_norm) WHERE email_norm <> '';
