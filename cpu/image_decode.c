// Image decoding for vision requests, from memory, with the system libpng (simplified API), libjpeg-turbo
// (TurboJPEG 3 when available, else TurboJPEG 2.1+) and libwebp. Output is 8-bit RGB, row-major, no padding.
// Transparent images are composited onto white, as Hugging Face processors do (transformers' convert_to_rgb).

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <png.h>
#include <turbojpeg.h>
#include <webp/decode.h>

#define SQUID_IMAGE_SIDE_MAX 16384
#define SQUID_IMAGE_PIXELS_MAX (64u * 1024u * 1024u)
#define SQUID_JPEG_MAX_SCANS 64

enum { FMT_UNKNOWN = 0, FMT_PNG = 1, FMT_JPEG = 2, FMT_WEBP = 3 };

static int sniff(const uint8_t* b, size_t n) {
    if (!b) return FMT_UNKNOWN;
    if (n >= 8 && memcmp(b, "\x89PNG\r\n\x1a\n", 8) == 0) return FMT_PNG;
    if (n >= 3 && b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF) return FMT_JPEG;
    if (n >= 12 && memcmp(b, "RIFF", 4) == 0 && memcmp(b + 8, "WEBP", 4) == 0) return FMT_WEBP;
    return FMT_UNKNOWN;
}

static int dims_ok(int w, int h) {
    return w > 0 && h > 0 && w <= SQUID_IMAGE_SIDE_MAX && h <= SQUID_IMAGE_SIDE_MAX &&
           (uint64_t)w * (uint64_t)h <= SQUID_IMAGE_PIXELS_MAX;
}

static int jpeg_colorspace_supported(int cs) {
    return cs == TJCS_RGB || cs == TJCS_YCbCr || cs == TJCS_GRAY;
}

// Fast structural JPEG scan counter so excessive-scan progressive JPEGs are rejected at probe time
// (before SSE headers are sent), matching TurboJPEG's decode-time scan limit.
static int jpeg_scans_within_limit(const uint8_t* buf, size_t len, int max_scans) {
    size_t i = 2; // skip SOI (FF D8)
    int scans = 0;
    int in_entropy = 0;
    while (i + 1 < len) {
        if (!in_entropy) {
            while (i < len && buf[i] != 0xFF) i++;
            while (i < len && buf[i] == 0xFF) i++;
            if (i >= len) break;
            const uint8_t marker = buf[i++];
            if (marker == 0x00) continue;
            if (marker == 0xD9) break; // EOI
            if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
            if (i + 2 > len) break;
            const size_t seg_len = ((size_t)buf[i] << 8) | (size_t)buf[i + 1];
            if (seg_len < 2 || i + seg_len > len) break;
            i += seg_len;
            if (marker == 0xDA) { // SOS
                scans++;
                if (scans > max_scans) return 0;
                in_entropy = 1;
            }
        } else {
            if (buf[i] != 0xFF) {
                i++;
                continue;
            }
            size_t j = i + 1;
            while (j < len && buf[j] == 0xFF) j++;
            if (j >= len) break;
            const uint8_t next = buf[j];
            if (next == 0x00 || (next >= 0xD0 && next <= 0xD7)) {
                i = j + 1; // byte-stuffed 0xFF or RSTn
                continue;
            }
            i = j - 1;
            in_entropy = 0;
        }
    }
    return 1;
}

// RGBA (straight alpha) -> RGB over white, in place-safe forward order (dst may alias src).
static void composite_white(const uint8_t* rgba, uint8_t* rgb, size_t pixels) {
    for (size_t i = 0; i < pixels; ++i) {
        const unsigned a = rgba[4 * i + 3];
        for (int c = 0; c < 3; ++c) {
            const unsigned v = rgba[4 * i + c];
            rgb[3 * i + c] = (uint8_t)((v * a + 255u * (255u - a) + 127u) / 255u);
        }
    }
}

// Returns the format (1 PNG, 2 JPEG, 3 WebP) and the size, 0 for an unsupported format, -1 for a broken,
// unsupported-variant (animated WebP, CMYK/YCCK/non-8-bit/excessive-scan JPEG), or oversized image.
int squid_image_probe(const uint8_t* buf, size_t len, int* w, int* h) {
    if (!w || !h) return -1;
    *w = 0;
    *h = 0;
    if (!buf || len == 0) return 0;
    const int fmt = sniff(buf, len);
    if (fmt == FMT_PNG) {
        png_image img;
        memset(&img, 0, sizeof img);
        img.version = PNG_IMAGE_VERSION;
        if (!png_image_begin_read_from_memory(&img, buf, len)) return -1;
        const png_uint_32 pw = img.width;
        const png_uint_32 ph = img.height;
        png_image_free(&img);
        if (pw == 0 || ph == 0 || pw > SQUID_IMAGE_SIDE_MAX || ph > SQUID_IMAGE_SIDE_MAX) return -1;
        *w = (int)pw;
        *h = (int)ph;
    } else if (fmt == FMT_JPEG) {
        if (len > 0xFFFFFFFFu) return -1;
#if defined(TURBOJPEG_VERSION_NUMBER) && TURBOJPEG_VERSION_NUMBER >= 3000000
        tjhandle tj = tj3Init(TJINIT_DECOMPRESS);
        if (!tj) return -1;
        (void)tj3Set(tj, TJPARAM_SCANLIMIT, SQUID_JPEG_MAX_SCANS);
        int ok = (tj3DecompressHeader(tj, buf, len) == 0);
        int jw = 0, jh = 0, cs = -1, prec = 0, prog = 0;
        if (ok) {
            jw = tj3Get(tj, TJPARAM_JPEGWIDTH);
            jh = tj3Get(tj, TJPARAM_JPEGHEIGHT);
            cs = tj3Get(tj, TJPARAM_COLORSPACE);
            prec = tj3Get(tj, TJPARAM_PRECISION);
            prog = tj3Get(tj, TJPARAM_PROGRESSIVE);
        }
        tj3Destroy(tj);
        if (!ok || !jpeg_colorspace_supported(cs) || prec != 8) return -1;
        if (prog && !jpeg_scans_within_limit(buf, len, SQUID_JPEG_MAX_SCANS)) return -1;
        *w = jw;
        *h = jh;
#else
        tjhandle tj = tjInitDecompress();
        if (!tj) return -1;
        int subsamp = 0, colorspace = -1;
        const int ok = tjDecompressHeader3(tj, buf, (unsigned long)len, w, h, &subsamp, &colorspace) == 0;
        tjDestroy(tj);
        if (!ok || !jpeg_colorspace_supported(colorspace)) return -1;
        if (!jpeg_scans_within_limit(buf, len, SQUID_JPEG_MAX_SCANS)) return -1;
#endif
    } else if (fmt == FMT_WEBP) {
        WebPBitstreamFeatures feat;
        if (WebPGetFeatures(buf, len, &feat) != VP8_STATUS_OK) return -1;
        if (feat.has_animation) return -1;
        *w = feat.width;
        *h = feat.height;
    } else {
        return 0;
    }
    return dims_ok(*w, *h) ? fmt : -1;
}

// Decodes to malloc'd RGB8 [h][w][3] (free with squid_image_free), or NULL.
uint8_t* squid_image_decode_rgb(const uint8_t* buf, size_t len, int* w, int* h) {
    const int fmt = squid_image_probe(buf, len, w, h);
    if (fmt <= 0) return NULL;
    const size_t pixels = (size_t)(*w) * (size_t)(*h);
    if (fmt == FMT_PNG) {
        png_image img;
        memset(&img, 0, sizeof img);
        img.version = PNG_IMAGE_VERSION;
        if (!png_image_begin_read_from_memory(&img, buf, len)) return NULL;
        if (img.width != (png_uint_32)(*w) || img.height != (png_uint_32)(*h)) {
            png_image_free(&img);
            return NULL;
        }
        img.format = PNG_FORMAT_RGBA;
        uint8_t* px = (uint8_t*)malloc(pixels * 4);
        if (!px) {
            png_image_free(&img);
            return NULL;
        }
        if (!png_image_finish_read(&img, NULL, px, 0, NULL)) {
            png_image_free(&img);
            free(px);
            return NULL;
        }
        composite_white(px, px, pixels);
        return px;  // realloc-free: the RGB data is a prefix of the buffer
    }
    if (fmt == FMT_JPEG) {
#if defined(TURBOJPEG_VERSION_NUMBER) && TURBOJPEG_VERSION_NUMBER >= 3000000
        tjhandle tj = tj3Init(TJINIT_DECOMPRESS);
        if (!tj) return NULL;
        (void)tj3Set(tj, TJPARAM_SCANLIMIT, SQUID_JPEG_MAX_SCANS);
        (void)tj3Set(tj, TJPARAM_FASTDCT, 0);
        if (tj3DecompressHeader(tj, buf, len) != 0 ||
            tj3Get(tj, TJPARAM_JPEGWIDTH) != *w ||
            tj3Get(tj, TJPARAM_JPEGHEIGHT) != *h ||
            !jpeg_colorspace_supported(tj3Get(tj, TJPARAM_COLORSPACE)) ||
            tj3Get(tj, TJPARAM_PRECISION) != 8) {
            tj3Destroy(tj);
            return NULL;
        }
        uint8_t* px = (uint8_t*)malloc(pixels * 3);
        if (px && tj3Decompress8(tj, buf, len, px, 0, TJPF_RGB) != 0) {
            // TurboJPEG returns -1 on non-fatal warnings (e.g., extraneous trailing bytes);
            // only treat TJERR_FATAL as a decode failure.
            if (tj3GetErrorCode(tj) != TJERR_WARNING) {
                free(px);
                px = NULL;
            }
        }
        tj3Destroy(tj);
        return px;
#else
        tjhandle tj = tjInitDecompress();
        if (!tj) return NULL;
        int flags = TJFLAG_ACCURATEDCT;
#ifdef TJFLAG_LIMITSCANS
        flags |= TJFLAG_LIMITSCANS;
#endif
        uint8_t* px = (uint8_t*)malloc(pixels * 3);
        if (px && tjDecompress2(tj, buf, (unsigned long)len, px, *w, 0, *h, TJPF_RGB, flags) != 0) {
#ifdef TJ_NUMERR
            if (tjGetErrorCode(tj) != TJERR_WARNING) {
                free(px);
                px = NULL;
            }
#else
            free(px);
            px = NULL;
#endif
        }
        tjDestroy(tj);
        return px;
#endif
    }
    // WebP: single-buffer decode via WebPDecoderConfig with strict dimension parity check.
    WebPDecoderConfig config;
    if (!WebPInitDecoderConfig(&config)) return NULL;
    if (WebPGetFeatures(buf, len, &config.input) != VP8_STATUS_OK ||
        config.input.has_animation ||
        config.input.width != *w ||
        config.input.height != *h) {
        return NULL;
    }
    const int has_alpha = config.input.has_alpha != 0;
    const size_t bpp = has_alpha ? 4u : 3u;
    const size_t buf_bytes = pixels * bpp;
    uint8_t* px = (uint8_t*)malloc(buf_bytes);
    if (!px) return NULL;

    config.output.colorspace = has_alpha ? MODE_RGBA : MODE_RGB;
    config.output.is_external_memory = 1;
    config.output.u.RGBA.rgba = px;
    config.output.u.RGBA.stride = (*w) * (int)bpp;
    config.output.u.RGBA.size = buf_bytes;

    const VP8StatusCode status = WebPDecode(buf, len, &config);
    const int out_w = config.output.width;
    const int out_h = config.output.height;
    WebPFreeDecBuffer(&config.output);
    if (status != VP8_STATUS_OK || out_w != *w || out_h != *h) {
        free(px);
        return NULL;
    }
    if (has_alpha) {
        composite_white(px, px, pixels);
    }
    return px;
}

void squid_image_free(uint8_t* p) { free(p); }
