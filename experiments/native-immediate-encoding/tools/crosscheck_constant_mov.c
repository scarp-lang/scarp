/* Independent C11 oracle for 64-bit CMP flags and MOV immediate classification.
 * Reads already-recorded native machine-code results: no executable memory,
 * no Rust code, and no Scarp compiler. Intended as a second-language check. */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(uint64_t)==8,"Need 64-bit unsigned values");

static uint64_t expected_flags(uint64_t a,uint64_t b){
    uint64_t difference=a-b;
    uint64_t result=0;
    unsigned parity=0;
    for(unsigned i=0;i<8;++i){parity ^= (unsigned)((difference>>i)&1U);}
    result |= (uint64_t)(a<b);
    result |= (uint64_t)(parity==0)<<2;
    result |= ((a^b^difference)>>4&UINT64_C(1))<<4;
    result |= (uint64_t)(difference==0)<<6;
    result |= ((difference>>63)&UINT64_C(1))<<7;
    result |= ((((a^b)&(a^difference))>>63)&UINT64_C(1))<<11;
    return result;
}
static unsigned expected_saving(unsigned reg,uint64_t value){
    if(value<=UINT64_C(0xFFFFFFFF))return reg==2?5U:4U;
    if(value>=UINT64_C(0xFFFFFFFF80000000))return 3U;
    return 0;
}
int main(int argc,char**argv){
    if(argc!=2){fprintf(stderr,"usage: crosscheck_constant_mov full-constant-sweep.csv\n");return 2;}
    FILE*fp=fopen(argv[1],"r");if(!fp){perror("fopen");return 2;}
    char buf[512];
    if(!fgets(buf,sizeof buf,fp)){fclose(fp);return 2;}
    buf[strcspn(buf,"\r\n")]='\0';
    if(strcmp(buf,"register,value_hex,a_hex,b_hex,orig_value_hex,new_value_hex,orig_flags_hex,new_flags_hex,orig_bytes,new_bytes,pass")){
        fprintf(stderr,"Incorrect CSV header\n");fclose(fp);return 2;
    }
    uint64_t total=0,changed=0;
    while(fgets(buf,sizeof buf,fp)){
        buf[strcspn(buf,"\r\n")]='\0';
        unsigned reg,orig_bytes,new_bytes,passed;
        uint64_t val,a,b,orig_val,new_val,orig_flags,new_flags;
        char tail='\0';
        int n=sscanf(buf,"%u,%" SCNx64 ",%" SCNx64 ",%" SCNx64 ",%" SCNx64
            ",%" SCNx64 ",%" SCNx64 ",%" SCNx64 ",%u,%u,%u%c",
            &reg,&val,&a,&b,&orig_val,&new_val,&orig_flags,&new_flags,
            &orig_bytes,&new_bytes,&passed,&tail);
        if(n!=11||!(reg==2||reg==8||reg==9)||passed!=1){
            fprintf(stderr,"Invalid row %" PRIu64 " (%d fields)\n",total,n);fclose(fp);return 1;
        }
        uint64_t flags=expected_flags(a,b);
        unsigned savings=expected_saving(reg,val);
        if(orig_val!=val||new_val!=val||orig_flags!=flags||new_flags!=flags||
           orig_bytes < new_bytes || orig_bytes-new_bytes!=savings){
            fprintf(stderr,"Mismatch row %" PRIu64 " register=%u val=%016" PRIx64 "\n",total,reg,val);
            fclose(fp);return 1;
        }
        changed += (uint64_t)(savings!=0);
        ++total;
    }
    if(ferror(fp)){perror("read");fclose(fp);return 2;}
    fclose(fp);
    if(total<1000||changed<100){fprintf(stderr,"Coverage too small: %" PRIu64 "\n",total);return 1;}
    printf("PASS C11 constant MOV oracle: rows=%" PRIu64 " changed_rows=%" PRIu64 "\n",total,changed);
    return 0;
}
