import java.security.MessageDigest;

public class HashExample {
    public static void main(String[] args) throws Exception {
        String input = "machine_learning";
        MessageDigest digest = MessageDigest.getInstance("SHA-512");
        byte[] hash = digest.digest(input.getBytes("UTF-8"));
        System.out.println("SHA-512 Hash: " + javax.xml.bind.DatatypeConverter.printHexBinary(hash));
    }
}
