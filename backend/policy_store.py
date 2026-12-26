"""SQLite policy snapshots and bounded answer cache. Caller owns the transaction."""
import hashlib
from uuid import uuid4

MAX_SIZE = 512
TTL_SECONDS = 3600
REASONS = ("ttl_expired", "lru_capacity", "policy_version_change")


def init(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS policy_versions(
        policy_version_id TEXT PRIMARY KEY, sha256 TEXT NOT NULL, markdown TEXT NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP, active INTEGER NOT NULL CHECK(active IN (0,1)))""")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_active ON policy_versions(active) WHERE active=1")
    conn.execute("""CREATE TABLE IF NOT EXISTS version_chunks(
        version_id TEXT, section_id TEXT, topic TEXT, content TEXT, sha256_hash TEXT,
        embedding BLOB, dim INTEGER, PRIMARY KEY(version_id, section_id))""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS immutable_policy
        BEFORE UPDATE OF policy_version_id,sha256,markdown,created_at ON policy_versions
        BEGIN SELECT RAISE(ABORT, 'policy snapshot is immutable'); END""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS immutable_chunks
        BEFORE UPDATE ON version_chunks
        BEGIN SELECT RAISE(ABORT, 'policy chunks are immutable'); END""")
    conn.execute("CREATE TABLE IF NOT EXISTS cache_stats(name TEXT PRIMARY KEY, n INTEGER NOT NULL)")


def publish(conn, staged, destination):
    """Publish while holding the SQLite write lock. Undo the rename if commit fails."""
    prior = destination.read_bytes() if destination.exists() else None
    staged.replace(destination)
    try:
        conn.commit()
    except BaseException:
        if prior is None:
            destination.unlink(missing_ok=True)
        else:
            staged.write_bytes(prior)
            staged.replace(destination)
        raise


def snapshot(conn, markdown):
    init(conn)
    digest = hashlib.sha256(markdown.encode()).hexdigest()
    row = conn.execute("SELECT policy_version_id,sha256 FROM policy_versions WHERE active=1").fetchone()
    if row and row[1] == digest:
        return row[0], False
    key = uuid4().hex
    conn.execute("UPDATE policy_versions SET active=0 WHERE active=1")
    conn.execute("INSERT INTO policy_versions(policy_version_id,sha256,markdown,active) VALUES(?,?,?,1)",
                 (key, digest, markdown))
    conn.execute("""INSERT INTO version_chunks
        SELECT ?,section_id,topic,content,sha256_hash,embedding,dim FROM chunks""", (key,))
    return key, True


def restore(conn, key):
    row = conn.execute("SELECT markdown,sha256 FROM policy_versions WHERE policy_version_id=?", (key,)).fetchone()
    if not row:
        raise KeyError(key)
    if hashlib.sha256(row[0].encode()).hexdigest() != row[1]:
        raise ValueError("Invalid snapshot")
    conn.execute("DELETE FROM chunks")
    conn.execute("DELETE FROM chunks_fts")
    conn.execute("""INSERT INTO chunks(section_id,topic,content,sha256_hash,embedding,dim)
        SELECT section_id,topic,content,sha256_hash,embedding,dim FROM version_chunks WHERE version_id=?""", (key,))
    conn.execute("INSERT INTO chunks_fts(section_id,topic,content) SELECT section_id,topic,content FROM chunks")
    conn.execute("UPDATE policy_versions SET active=0 WHERE active=1")
    conn.execute("UPDATE policy_versions SET active=1 WHERE policy_version_id=?", (key,))
    return row[0], purge(conn)


def count(conn, name, n=1):
    if n:
        conn.execute("""INSERT INTO cache_stats VALUES(?,?)
            ON CONFLICT(name) DO UPDATE SET n=n+excluded.n""", (name,n))


def purge(conn):
    n = conn.execute("DELETE FROM semantic_cache").rowcount
    count(conn, "policy_version_change", n)
    return n


def trim(conn):
    expired = conn.execute("DELETE FROM semantic_cache WHERE created_at <= datetime('now', ?)",
                           (f"-{TTL_SECONDS} seconds",)).rowcount
    count(conn, "ttl_expired", expired)
    removed = conn.execute("""DELETE FROM semantic_cache WHERE id IN (
        SELECT id FROM semantic_cache ORDER BY COALESCE(last_used,unixepoch(created_at)) DESC,
        id DESC LIMIT -1 OFFSET ?)""", (MAX_SIZE,)).rowcount
    count(conn, "lru_capacity", removed)


def metrics(conn):
    trim(conn)
    stats = dict(conn.execute("SELECT name,n FROM cache_stats"))
    reasons = {k: stats.get(k,0) for k in REASONS}
    return dict(hits=stats.get("hits",0), misses=stats.get("misses",0),
                evictions=sum(reasons.values()), eviction_reasons=reasons, max_size=MAX_SIZE,
                current_size=conn.execute("SELECT count(*) FROM semantic_cache").fetchone()[0])
