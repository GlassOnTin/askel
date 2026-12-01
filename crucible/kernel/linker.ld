ENTRY(_start32)

PHDRS
{
    boot PT_LOAD FLAGS(5); /* R | X */
    data PT_LOAD FLAGS(6); /* R | W */
    note PT_NOTE FLAGS(4); /* R */
}

SECTIONS
{
    . = 0x00100000;

    .note.Xen ALIGN(4) : {
        KEEP(*(.note.Xen))
    } :boot :note

    .text ALIGN(4096) : {
        KEEP(*(.text.boot))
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

    /DISCARD/ : {
        *(.eh_frame*)
        *(.comment*)
    }
}
