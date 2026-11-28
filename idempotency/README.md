# Idempotent payment API (LLD)

Code for the video "Design a payment API that never charges twice".

- `NaiveIdempotentPaymentService`: the check-then-act version everyone writes first (double-charges under concurrent retries)
- `IdempotentPaymentService`: decorator that claims the key first, rejects key reuse, replays completed responses, returns 409 while in progress and takes over stale locks after a crash
- `RetryPolicy`: the client side of a 409, exponential backoff with jitter (seeded in the test: waits 0.615 s, 1.249 s, 1.697 s, 5.589 s)
- `InMemoryIdempotencyStore` (tests) and `JdbcIdempotencyStore` (PostgreSQL, `INSERT ... ON CONFLICT DO NOTHING`)

Run the tests (Java 17+, no dependencies):

```
javac -d out $(find src -name "*.java") && java -cp out payments.IdempotencyTests
```

`JdbcIdempotencyStore` compiles against plain JDBC; it has not been run against a live PostgreSQL here.
