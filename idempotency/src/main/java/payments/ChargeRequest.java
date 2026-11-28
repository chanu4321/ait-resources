package payments;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;

/** What the client asks for. The idempotency key identifies the user's intent, not the HTTP request. */
public record ChargeRequest(String idempotencyKey, String customerId, long amountCents, String currency) {

    public ChargeRequest {
        if (idempotencyKey == null || idempotencyKey.isBlank() || idempotencyKey.length() > 255)
            throw new IllegalArgumentException("idempotency key must be 1-255 characters");
        if (amountCents <= 0) throw new IllegalArgumentException("amount must be positive");
    }

    /** Hash of everything except the key: a retry must send exactly the same request. */
    public String fingerprint() {
        String body = customerId + "|" + amountCents + "|" + currency;
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256").digest(body.getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(digest);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}
