// Independently check arithmetic CSV oracles with C arithmetic and 128-bit intermediates.
// Compiles with GCC/Clang on Linux x86-64; does not compile the Scarp source.
#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned __int128 u128;
typedef __int128 s128;

static uint64_t parse_hex(const char *s) {
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 16);
    if (errno || *end) { fprintf(stderr, "invalid hex: %s\n", s); exit(2); }
    return (uint64_t)v;
}

static int verify(char **fields, unsigned long line) {
    const char *op=fields[0],*mode=fields[1];
    int bits = atoi(fields[2]),sign = atoi(fields[3]);
    uint64_t a = parse_hex(fields[4]),b=parse_hex(fields[5]);
    uint64_t got = parse_hex(fields[6]); int flag=atoi(fields[7]);
    if (!(bits==8||bits==16||bits==32||bits==64)|| (sign!=0&&sign!=1)) return 2;
    uint64_t mask=bits==64?UINT64_MAX:(UINT64_C(1)<<bits)-1;
    a&=mask; b&=mask;
    // The sign extension uses unsigned shifts and unsigned subtraction only.
    s128 l=sign&&(a&(UINT64_C(1)<<(bits-1)))?(s128)a-((s128)1<<bits):(s128)a;
    s128 r=sign&&(b&(UINT64_C(1)<<(bits-1)))?(s128)b-((s128)1<<bits):(s128)b;
    s128 x = 0;
    u128 ux = 0;
    // Signed 64-bit products fit signed 128; unsigned 64-bit products do
    // NOT fit signed 128. Use a separate unsigned path to avoid C UB.
    if (sign) {
        if (!strcmp(op,"add"))x=l+r;
        else if (!strcmp(op,"subtract"))x=l-r;
        else if (!strcmp(op,"multiply"))x=l*r;
        else return 2;
    } else {
        if (!strcmp(op,"add"))ux=(u128)a+(u128)b;
        else if (!strcmp(op,"subtract")) {
            // Track borrow separately; unsigned subtraction is modular.
            ux=(u128)((uint64_t)(a-b));
        } else if (!strcmp(op,"multiply"))ux=(u128)a*(u128)b;
        else return 2;
    }
    s128 low=sign? -((s128)1<<(bits-1)):0;
    s128 high=sign? ((s128)1<<(bits-1))-1:((s128)1<<bits)-1;
    int over=sign ? (x<low||x>high) : (!strcmp(op,"subtract") ? (a<b) : ux>(u128)high);
    if (!strcmp(mode,"wrap"))over=0;
    else if (!strcmp(mode,"overflow")){}
    else if (!strcmp(mode,"saturate")) {
        if (sign) {if(x<low)x=low; if(x>high)x=high;}
        else if (!strcmp(op,"subtract") && a<b)ux=0;
        else if (ux>(u128)high)ux=(u128)high;
    } else return 2;
    uint64_t actual=(uint64_t)((sign?(u128)x:ux)&mask);
    if (sign && (actual&(UINT64_C(1)<<(bits-1))) && bits!=64)actual|=~mask;
    if (actual!=got||over!=flag){
        fprintf(stderr,"line %lu MISMATCH expected=%016" PRIx64 "/%d got=%016" PRIx64 "/%d\n",line,actual,over,got,flag);
        return 1;
    }
    return 0;
}
int main(int argc,char**argv){
    if(argc!=2){fprintf(stderr,"usage: %s vectors/arithmetic.csv\n",argv[0]);return 2;}
    FILE *fp=fopen(argv[1],"r");if(!fp){perror("fopen");return 2;}
    char *line=NULL;size_t cap=0;ssize_t n;unsigned long lineno=0,ok=0;
    while((n=getline(&line,&cap,fp))>=0){
        lineno++;if(lineno==1)continue;
        char *fields[13]={0};size_t i=0;char *save=NULL;
        for(char *p=strtok_r(line,",\r\n",&save);p&&i<13;p=strtok_r(NULL,",\r\n",&save))fields[i++]=p;
        if(i!=11&&i!=13){fprintf(stderr,"Bad columns on line %lu (%zu)\n",lineno,i);return 2;}
        int rc=verify(fields,lineno);if(rc){free(line);fclose(fp);return rc;}
        if (i==13 && (strcmp(fields[6],fields[8]) || strcmp(fields[6],fields[10]) ||
             atoi(fields[7])!=atoi(fields[9]) || atoi(fields[7])!=atoi(fields[11]) || atoi(fields[12])!=1)) {
            fprintf(stderr, "Candidate/baseline mismatch at line %lu\n",lineno);
            return 1;
        }
        ok++;
    }
    free(line);fclose(fp);printf("C 128-bit oracle: PASS %lu arithmetic rows\n",ok);return 0;
}
