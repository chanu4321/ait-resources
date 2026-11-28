package payments;

public interface PaymentService {
    Receipt charge(ChargeRequest request);
}
