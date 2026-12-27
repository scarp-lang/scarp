#define _POSIX_C_SOURCE 200809L
/* Exploratory CPU wallclock comparison of equivalent independent x86 specimens.
   Does not benchmark Scarp compiler output or promise a runtime speedup. */
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef struct { uint64_t value, overflow; } Result;
typedef Result (*native_fn)(uint64_t,uint64_t);
_Static_assert(sizeof(Result)==16,"SysV two-register result expected");

struct runnable { void *memory; size_t allocated; native_fn fn; };

static struct runnable load_blob(const char *path){
    FILE *f=fopen(path,"rb"); if(!f){perror(path);exit(2);}
    if(fseek(f,0,SEEK_END)){perror("seek");exit(2);}
    long size=ftell(f); if(size<1 || size>4096){fprintf(stderr,"invalid blob size %ld\n",size);exit(2);}
    rewind(f);
    size_t page=(size_t)sysconf(_SC_PAGESIZE);
    unsigned char *buf=mmap(NULL,page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(buf==MAP_FAILED){perror("mmap");exit(2);}
    if(fread(buf,1,(size_t)size,f)!=(size_t)size){perror("read");exit(2);}
    fclose(f);
    if(mprotect(buf,page,PROT_READ|PROT_EXEC)){perror("mprotect");exit(2);}
    union {void *pointer; native_fn function;} convert={.pointer=buf};
    return (struct runnable){buf,page,convert.function};
}
static uint64_t stamp(void){
    struct timespec t; if(clock_gettime(CLOCK_MONOTONIC_RAW,&t)){perror("clock_gettime");exit(2);}
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static uint64_t canonical(uint64_t raw, int bits, int sign){
    if(bits==64)return raw;
    uint64_t mask=(UINT64_C(1)<<bits)-1;
    raw &= mask;
    if(sign && (raw & (UINT64_C(1)<<(bits-1))))raw |= ~mask;
    return raw;
}
static uint64_t iter(struct runnable runnable, unsigned long loops, int bits, int sign, uint64_t *nanos){
    uint64_t total=0;uint64_t start=stamp();
    for(unsigned long i=0;i<loops;i++){
        uint64_t a=canonical(((uint64_t)i*UINT64_C(0x9e3779b97f4a7c15)) ^ UINT64_C(0xfedcba9876543210),bits,sign);
        uint64_t b=canonical(((uint64_t)i*UINT64_C(0xbf58476d1ce4e5b9)) ^ UINT64_C(0x0123456789abcdef),bits,sign);
        Result r=runnable.fn(a,b);
        // The return values are observed, so even an optimizing C compiler
        // cannot elide actual calls through executable function pointers.
        total += (r.value ^ (r.overflow << 1));
    }
    *nanos=stamp()-start;return total;
}
int main(int argc,char**argv){
    if(argc!=8){fprintf(stderr,"usage: %s old.bin new.bin label width signed iterations trials\n",argv[0]);return 2;}
    int width=atoi(argv[4]),sign=atoi(argv[5]);
    unsigned long count=strtoul(argv[6],NULL,10);int trials=atoi(argv[7]);
    if((width!=8&&width!=16&&width!=32&&width!=64)||!(sign==0||sign==1)||count==0||trials<2||trials>100){return 2;}
    struct runnable old=load_blob(argv[1]),new=load_blob(argv[2]);
    // Native return-value parity independent of timing.
    for(int k=0;k<16;k++){
        uint64_t a=canonical((uint64_t)k*UINT64_C(0x0101010101010101),width,sign);
        uint64_t b=canonical((uint64_t)(k+1)*UINT64_C(0x7f7f7f7f7f7f7f7f),width,sign);
        Result o=old.fn(a,b),n=new.fn(a,b);
        if(o.value!=n.value||o.overflow!=n.overflow){fprintf(stderr,"FAIL: return mismatch\n");return 1;}
    }
    printf("label,variant,trial,iterations,total_ns,ns_per_call,checksum\n");
    for(int trial=0;trial<trials;trial++){
        uint64_t durations[2],checks[2];
        if(trial%2==0){checks[0]=iter(old,count,width,sign,&durations[0]);checks[1]=iter(new,count,width,sign,&durations[1]);}
        else {checks[1]=iter(new,count,width,sign,&durations[1]);checks[0]=iter(old,count,width,sign,&durations[0]);}
        if(checks[0]!=checks[1]){fprintf(stderr,"FAIL: checksum mismatch\n");return 1;}
        printf("%s,original,%d,%lu,%" PRIu64 ",%.6f,%" PRIu64 "\n",argv[3],trial,count,durations[0],(double)durations[0]/(double)count,checks[0]);
        printf("%s,optimized,%d,%lu,%" PRIu64 ",%.6f,%" PRIu64 "\n",argv[3],trial,count,durations[1],(double)durations[1]/(double)count,checks[1]);
    }
    munmap(old.memory,old.allocated);munmap(new.memory,new.allocated);
    return 0;
}
