/* Independent C11 bit-by-bit leading-zero oracle for the paired native CSV.
 * Reads fixture rows, without loading or executing any binary code.
 * This is NOT a Scarp interpreter or a test of its compiled object.
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(uint64_t) == 8, "Expected 64-bit uint64_t");

static uint64_t count_leading_zero_bits(uint64_t value, unsigned width) {
    uint64_t count = 0;
    for (unsigned pos = width; pos > 0; --pos) {
        if ((value >> (pos - 1)) & UINT64_C(1)) {
            break;
        }
        ++count;
    }
    return count;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s full-leading-zeros.csv\n", argv[0]);
        return 2;
    }
    FILE *input = fopen(argv[1], "r");
    if (!input) {
        perror("fopen");
        return 2;
    }
    char line[512];
    if (!fgets(line, sizeof line, input)) {
        fclose(input);
        return 2;
    }
    line[strcspn(line, "\r\n")] = '\0';
    if (strcmp(line, "bits,signed,value_raw,expected,original,optimized,pass") != 0) {
        fprintf(stderr, "Unexpected leading-zero CSV header\n");
        fclose(input);
        return 2;
    }
    uint64_t rows = 0, zero_rows = 0;
    while (fgets(line, sizeof line, input)) {
        line[strcspn(line, "\r\n")] = '\0';
        unsigned width, is_signed, passed;
        uint64_t raw, expected, original, optimized;
        /* SCNx64/SCNu64 keep exact parsing portable across LP64 and LLP64. */
        char tail = '\0';
        int fields = sscanf(line,
            "%u,%u,%" SCNx64 ",%" SCNu64 ",%" SCNu64 ",%" SCNu64 ",%u%c",
            &width, &is_signed, &raw, &expected, &original, &optimized, &passed, &tail);
        if (fields != 7 || (width != 8 && width != 16 && width != 32 && width != 64) ||
            is_signed > 1 || passed != 1) {
            fprintf(stderr, "Malformed row at index %" PRIu64 " (fields=%d)\n", rows, fields);
            fclose(input);
            return 1;
        }
        uint64_t mask = width == 64 ? UINT64_MAX : ((UINT64_C(1) << width) - 1);
        uint64_t val = raw & mask;
        uint64_t oracle = count_leading_zero_bits(val, width);
        if (val == 0) ++zero_rows;
        if (expected != oracle || original != oracle || optimized != oracle) {
            fprintf(stderr, "Mismatch at row %" PRIu64 " (width %u, raw %016" PRIx64 ")\n",
                rows, width, raw);
            fclose(input);
            return 1;
        }
        ++rows;
    }
    if (ferror(input)) {
        perror("fgets");
        fclose(input);
        return 2;
    }
    fclose(input);
    if (rows == 0 || zero_rows == 0) {
        fprintf(stderr, "Missing ordinary/zero case controls\n");
        return 1;
    }
    printf("PASS C11 leading-zero oracle: rows=%" PRIu64 " zero_rows=%" PRIu64 "\n", rows, zero_rows);
    return 0;
}
