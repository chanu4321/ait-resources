package payments;

import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Timestamp;
import java.time.Instant;
import java.util.Optional;
import javax.sql.DataSource;

/**
 * PostgreSQL. The PRIMARY KEY on idempotency_keys.key does the hard work: of two inserts racing, exactly one wins.
 *
 * CREATE TABLE idempotency_keys (
 *   key            text PRIMARY KEY,
 *   fingerprint    text        NOT NULL,
 *   status         text        NOT NULL,      -- STARTED | COMPLETED
 *   payment_id     text,
 *   outcome        text,
 *   amount_cents   bigint,
 *   locked_at      timestamptz NOT NULL,
 *   created_at     timestamptz NOT NULL DEFAULT now()   -- delete rows older than 24 h
 * );
 */
public class JdbcIdempotencyStore implements IdempotencyStore {
    private final DataSource db;

    public JdbcIdempotencyStore(DataSource db) {
        this.db = db;
    }

    @Override
    public boolean tryClaim(String key, String fingerprint, Instant now) {
        String sql = "INSERT INTO idempotency_keys (key, fingerprint, status, locked_at) VALUES (?, ?, 'STARTED', ?) "
                   + "ON CONFLICT (key) DO NOTHING";
        try (Connection c = db.getConnection(); PreparedStatement s = c.prepareStatement(sql)) {
            s.setString(1, key);
            s.setString(2, fingerprint);
            s.setTimestamp(3, Timestamp.from(now));
            return s.executeUpdate() == 1;
        } catch (SQLException e) {
            throw new IllegalStateException(e);
        }
    }

    @Override
    public Optional<IdempotencyRecord> find(String key) {
        String sql = "SELECT fingerprint, status, payment_id, outcome, amount_cents, locked_at FROM idempotency_keys WHERE key = ?";
        try (Connection c = db.getConnection(); PreparedStatement s = c.prepareStatement(sql)) {
            s.setString(1, key);
            try (ResultSet rs = s.executeQuery()) {
                if (!rs.next()) return Optional.empty();
                Receipt response = rs.getString("payment_id") == null ? null
                        : new Receipt(rs.getString("payment_id"), Receipt.Outcome.valueOf(rs.getString("outcome")), rs.getLong("amount_cents"));
                return Optional.of(new IdempotencyRecord(key, rs.getString("fingerprint"),
                        IdempotencyRecord.Status.valueOf(rs.getString("status")), response, rs.getTimestamp("locked_at").toInstant()));
            }
        } catch (SQLException e) {
            throw new IllegalStateException(e);
        }
    }

    @Override
    public boolean takeOver(String key, Instant staleBefore, Instant now) {
        String sql = "UPDATE idempotency_keys SET locked_at = ? WHERE key = ? AND status = 'STARTED' AND locked_at < ?";
        try (Connection c = db.getConnection(); PreparedStatement s = c.prepareStatement(sql)) {
            s.setTimestamp(1, Timestamp.from(now));
            s.setString(2, key);
            s.setTimestamp(3, Timestamp.from(staleBefore));
            return s.executeUpdate() == 1;
        } catch (SQLException e) {
            throw new IllegalStateException(e);
        }
    }

    @Override
    public void complete(String key, Receipt response) {
        // In production, run this in the same transaction as the INSERT into payments.
        String sql = "UPDATE idempotency_keys SET status = 'COMPLETED', payment_id = ?, outcome = ?, amount_cents = ? WHERE key = ?";
        try (Connection c = db.getConnection(); PreparedStatement s = c.prepareStatement(sql)) {
            s.setString(1, response.paymentId());
            s.setString(2, response.outcome().name());
            s.setLong(3, response.amountCents());
            s.setString(4, key);
            s.executeUpdate();
        } catch (SQLException e) {
            throw new IllegalStateException(e);
        }
    }
}
