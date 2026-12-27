# PostgreSQL unique-constraint failures

PostgreSQL SQLSTATE 23505 is unique_violation. It means an INSERT or UPDATE attempted to create a row whose key conflicts with an existing row protected by a UNIQUE constraint or primary key. Inspect the constraint name in the error's DETAIL field, then query the conflicting key and decide whether the operation should use an UPSERT, update an existing row, or reject duplicate input. Do not remove the constraint merely to silence the error.
