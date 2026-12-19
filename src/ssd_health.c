// Read-only Apple Silicon NVMe health query. No raw device access or serials.
// Interface IDs and layout: smartmontools os_darwin.h / NVMeSMARTLib.
// Isolated helper so unsupported drivers cannot interrupt the inference service.
#include <IOKit/IOKitLib.h>
#include <IOKit/IOCFPlugIn.h>
#include <CoreFoundation/CoreFoundation.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef struct {
    IUNKNOWN_C_GUTS;
    UInt16 version, revision;
    IOReturn (*readHealth)(void *, void *);
} SmartInterface;

static uint64_t le64(const unsigned char *p) {
    uint64_t x;
    memcpy(&x, p, sizeof(x));
    return CFSwapInt64LittleToHost(x);
}
int main(void) {
    io_service_t dev=IOServiceGetMatchingService(kIOMainPortDefault,
        IOServiceMatching("IOEmbeddedNVMeBlockDevice"));
    if (!dev) return 1;
    IOCFPlugInInterface **plugin=NULL;
    SmartInterface **smart=NULL;
    SInt32 score=0;
    CFUUIDRef type=CFUUIDCreateFromString(NULL,CFSTR("AA0FA6F9-C2D6-457F-B10B-59A13253292F"));
    CFUUIDRef iid=CFUUIDCreateFromString(NULL,CFSTR("CCD1DB19-FD9A-4DAF-BF95-12454B230AB6"));
    int result=1;
    unsigned char data[4096]={0};
    if (IOCreatePlugInInterfaceForService(dev,type,kIOCFPlugInInterfaceID,&plugin,&score)
        || !plugin) goto done;
    if ((*plugin)->QueryInterface(plugin,CFUUIDGetUUIDBytes(iid),(LPVOID*)&smart)
        || !smart || !(*smart)->readHealth) goto done;
    if ((*smart)->readHealth(smart,data) || le64(data+56) || !le64(data+48)) goto done;
    printf("{\"units\":%llu,\"wear_percent\":%u,\"warning\":%u,\"media_errors\":%llu}\n",
        le64(data+48),data[5],data[0],le64(data+160));
    result=0;
done:
    if (smart) (*smart)->Release(smart);
    if (plugin) IODestroyPlugInInterface(plugin);
    CFRelease(iid);
    CFRelease(type);
    IOObjectRelease(dev);
    return result;
}
