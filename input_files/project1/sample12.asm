section .data
message db 'Encrypting Data...', 0

section .text
global _start
_start:
    mov edx, 18
    mov ecx, message
    mov ebx, 1
    mov eax, 4
    int 0x80

    mov eax, 1
    xor ebx, ebx
    int 0x80
