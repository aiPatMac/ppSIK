#include <stdio.h>
#include <openssl/sha.h>

int main() {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    const char *input = "neural_crypto";
    SHA256((unsigned char*)input, strlen(input), hash);
    
    printf("SHA256: ");
    for (int i = 0; i < SHA256_DIGEST_LENGTH; i++)
        printf("%02x", hash[i]);
    printf("\n");
    return 0;
}
