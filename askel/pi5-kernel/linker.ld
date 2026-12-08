ENTRY(_start)

PHDRS
{
    boot PT_LOAD FLAGS(5); /* R | X */
    data PT_LOAD FLAGS(6); /* R | W */
}

SECTIONS
{
    /* Standard ARM64 / Raspberry Pi 5 64-bit `kernel=askel_2712.img` load base */
    . = 0x00080000;
    __image_start = .;

    .text : {
        KEEP(*(.text.head))
        . = ALIGN(2048);
        KEEP(*(.text.vectors))
        *(.text .text.*)
    } :boot

    .rodata ALIGN(4096) : {
        *(.rodata .rodata.*)
    } :boot

    .data ALIGN(4096) : {
        *(.data .data.*)
    } :data

    .bss ALIGN(4096) : {
        __bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(16);
        __bss_end = .;
        . = ALIGN(4096);
        __stack_bottom = .;
        . += 65536;
        __stack_top = .;
    } :data

    . = ALIGN(4096);
    __image_end = .;
    __image_size = __image_end - __image_start;

    /DISCARD/ : {
        *(.eh_frame*)
        *(.comment*)
    }
}
