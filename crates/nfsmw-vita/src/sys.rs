//! Low-level VitaSDK and vitaGL FFI bindings for PS Vita.
#![allow(non_upper_case_globals, non_camel_case_types, non_snake_case, dead_code)]

use core::ffi::c_void;

// Vita runtime exported memory symbols
//
// The heap is the budget the GL pool does not touch: the drive needs ~64 MiB of
// app data (index, bundles, physics, the library upload spike), and whatever the
// heap does not claim turns into vitaGL's pool. The 192 MiB heap left the pool
// nothing (see the init below) and the device ran out of memory mid-drive.
#[unsafe(no_mangle)]
pub static _newlib_heap_size_user: u32 = 128 * 1024 * 1024;
#[unsafe(no_mangle)]
pub static sceLibcHeapSize: u32 = 4 * 1024 * 1024;
#[unsafe(no_mangle)]
pub static sceUserMainThreadStackSize: u32 = 8 * 1024 * 1024;
#[unsafe(no_mangle)]
pub static sceUserMainThreadPriority: i32 = 0x60;

// ScePower and kernel
unsafe extern "C" {
    pub fn scePowerSetArmClockFrequency(freq: i32) -> i32;
    pub fn scePowerSetBusClockFrequency(freq: i32) -> i32;
    pub fn scePowerSetGpuClockFrequency(freq: i32) -> i32;
    pub fn scePowerSetGpuXbarClockFrequency(freq: i32) -> i32;
    pub fn sceKernelPowerTick(tick_type: i32) -> i32;
    pub fn sceKernelGetSystemTimeWide() -> u64;
    pub fn sceClibPrintf(fmt: *const u8, ...) -> i32;
    pub fn sceIoMkdir(dir: *const u8, mode: u32) -> i32;
}

// SceCtrl
/// `SceGxm` multisampling for the vitaGL init: 0 is 4x, 1 none, 2 2x — the
/// opposite of what the names suggest. 4x quadruples the framebuffer cost.
pub const SCE_GXM_MULTISAMPLE_NONE: u32 = 1;

#[repr(C)]
#[derive(Default, Copy, Clone, Debug)]
pub struct SceCtrlData {
    pub time_stamp: u64,
    pub buttons: u32,
    pub lx: u8,
    pub ly: u8,
    pub rx: u8,
    pub ry: u8,
    pub up: [u8; 4],
    pub right: [u8; 4],
    pub down: [u8; 4],
    pub left: [u8; 4],
    pub lt: [u8; 4],
    pub rt: [u8; 4],
    pub l1: [u8; 4],
    pub r1: [u8; 4],
    pub triangle: [u8; 4],
    pub circle: [u8; 4],
    pub cross: [u8; 4],
    pub square: [u8; 4],
    pub reserved: [u8; 4],
}

pub const SCE_CTRL_SELECT: u32 = 0x00000001;
pub const SCE_CTRL_START: u32 = 0x00000008;
pub const SCE_CTRL_UP: u32 = 0x00000010;
pub const SCE_CTRL_RIGHT: u32 = 0x00000020;
pub const SCE_CTRL_DOWN: u32 = 0x00000040;
pub const SCE_CTRL_LEFT: u32 = 0x00000080;
pub const SCE_CTRL_LTRIGGER: u32 = 0x00000100;
pub const SCE_CTRL_RTRIGGER: u32 = 0x00000200;
pub const SCE_CTRL_TRIANGLE: u32 = 0x00001000;
pub const SCE_CTRL_CIRCLE: u32 = 0x00002000;
pub const SCE_CTRL_CROSS: u32 = 0x00004000;
pub const SCE_CTRL_SQUARE: u32 = 0x00008000;
pub const SCE_CTRL_MODE_ANALOG: i32 = 1;

unsafe extern "C" {
    pub fn sceCtrlSetSamplingMode(mode: i32) -> i32;
    pub fn sceCtrlPeekBufferPositive(port: i32, pad: *mut SceCtrlData, count: i32) -> i32;
}

// SceAudioOut
pub const SCE_AUDIO_OUT_PORT_TYPE_MAIN: i32 = 0;
pub const SCE_AUDIO_OUT_MODE_STEREO: i32 = 1;

unsafe extern "C" {
    pub fn sceAudioOutOpenPort(port_type: i32, len: i32, freq: i32, mode: i32) -> i32;
    pub fn sceAudioOutReleasePort(port: i32) -> i32;
    pub fn sceAudioOutOutput(port: i32, buf: *const c_void) -> i32;
    pub fn sceKernelGetThreadCurrentPriority() -> i32;
    pub fn sceKernelGetThreadId() -> i32;
    pub fn sceKernelChangeThreadPriority(thid: i32, priority: i32) -> i32;
}

// OpenGL ES 2.0 & vitaGL
pub const GL_DEPTH_BUFFER_BIT: u32 = 0x00000100;
pub const GL_COLOR_BUFFER_BIT: u32 = 0x00004000;
pub const GL_TRIANGLES: u32 = 0x0004;
pub const GL_FLOAT: u32 = 0x1406;
pub const GL_UNSIGNED_BYTE: u32 = 0x1401;
pub const GL_UNSIGNED_SHORT: u32 = 0x1403;
pub const GL_DEPTH_TEST: u32 = 0x0B71;
pub const GL_BLEND: u32 = 0x0BE2;
pub const GL_CULL_FACE: u32 = 0x0B44;
pub const GL_TEXTURE_2D: u32 = 0x0DE1;
pub const GL_RGBA: u32 = 0x1908;
pub const GL_SRC_ALPHA: u32 = 0x0302;
pub const GL_ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
pub const GL_ONE: u32 = 1;
pub const GL_ZERO: u32 = 0;
pub const GL_ARRAY_BUFFER: u32 = 0x8892;
pub const GL_ELEMENT_ARRAY_BUFFER: u32 = 0x8893;
pub const GL_STATIC_DRAW: u32 = 0x88E4;
pub const GL_DYNAMIC_DRAW: u32 = 0x88E8;
pub const GL_VERTEX_SHADER: u32 = 0x8B31;
pub const GL_FRAGMENT_SHADER: u32 = 0x8B30;
pub const GL_COMPILE_STATUS: u32 = 0x8B81;
pub const GL_LINK_STATUS: u32 = 0x8B82;
pub const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
pub const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;
/// `GL_TEXTURE_LOD_BIAS`: shifts the mip selection toward sharper (negative) levels.
pub const GL_TEXTURE_LOD_BIAS: u32 = 0x8501;
pub const GL_LINEAR: i32 = 0x2601;
pub const GL_NEAREST: i32 = 0x2600;
pub const GL_LINEAR_MIPMAP_LINEAR: i32 = 0x2703;
pub const GL_TEXTURE_WRAP_S: u32 = 0x2802;
pub const GL_TEXTURE_WRAP_T: u32 = 0x2803;
pub const GL_REPEAT: i32 = 0x2901;
pub const GL_CLAMP_TO_EDGE: i32 = 0x812F;

pub const GL_BACK: u32 = 0x0405;
pub const GL_ONE_MINUS_SRC_COLOR: u32 = 0x0301;
pub const GL_LEQUAL: u32 = 0x0203;
pub const GL_GREATER: u32 = 0x0204;
pub const GL_ALPHA_TEST: u32 = 0x0BC0;
pub const GL_FOG: u32 = 0x0B60;
pub const GL_FOG_MODE: u32 = 0x0B65;
pub const GL_FOG_START: u32 = 0x0B63;
pub const GL_FOG_END: u32 = 0x0B64;
pub const GL_FOG_COLOR: u32 = 0x0B66;
pub const GL_LIGHTING: u32 = 0x0B50;
pub const GL_COLOR_MATERIAL: u32 = 0x0B57;
pub const GL_FRONT_AND_BACK: u32 = 0x0408;
pub const GL_AMBIENT_AND_DIFFUSE: u32 = 0x1602;
pub const GL_SHININESS: u32 = 0x1601;
pub const GL_EMISSION: u32 = 0x1600;
pub const GL_LIGHT_MODEL_AMBIENT: u32 = 0x0B53;
pub const GL_LIGHT_MODEL_TWO_SIDE: u32 = 0x0B54;
pub const GL_LIGHT0: u32 = 0x4000;
pub const GL_POSITION: u32 = 0x1203;
pub const GL_DIFFUSE: u32 = 0x1201;
pub const GL_AMBIENT: u32 = 0x1200;
pub const GL_SPECULAR: u32 = 0x1202;
pub const GL_MODELVIEW: u32 = 0x1700;
pub const GL_PROJECTION: u32 = 0x1701;
pub const GL_VERTEX_ARRAY: u32 = 0x8074;
pub const GL_NORMAL_ARRAY: u32 = 0x8075;
pub const GL_COLOR_ARRAY: u32 = 0x8076;
pub const GL_TEXTURE_COORD_ARRAY: u32 = 0x8078;

// S3TC DXT formats
pub const GL_COMPRESSED_RGB_S3TC_DXT1_EXT: u32 = 0x83F0;
pub const GL_COMPRESSED_RGBA_S3TC_DXT3_EXT: u32 = 0x83F2;
pub const GL_COMPRESSED_RGBA_S3TC_DXT5_EXT: u32 = 0x83F3;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Mallinfo {
    pub arena: i32,
    pub ordblks: i32,
    pub smblks: i32,
    pub hblks: i32,
    pub hblkhd: i32,
    pub usmblks: i32,
    pub fsmblks: i32,
    pub uordblks: i32,
    pub fordblks: i32,
    pub keepcost: i32,
}

/// Cached `vglMemFree(kind)`: the call walks the allocator's mspace stats and costs
/// ~20-25 ms on hardware, while streaming reads it several times per frame (and the
/// logs too). Values refresh every 500 ms; the pressure policy only needs the
/// approximate headroom, not a per-call census.
pub fn mem_free(kind: u32) -> usize {
    use core::sync::atomic::{AtomicU64, Ordering};
    // Packed (stamp_ms << 32) | bytes, one slot per kind.
    static CACHE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    let slot = (kind as usize).min(1);
    let now_ms = (unsafe { sceKernelGetSystemTimeWide() } / 1000) as u32;
    let packed = CACHE[slot].load(Ordering::Relaxed);
    let stamp = (packed >> 32) as u32;
    if packed != 0 && now_ms.wrapping_sub(stamp) < 500 {
        return (packed & 0xFFFF_FFFF) as usize;
    }
    let bytes = unsafe { vglMemFree(kind) };
    CACHE[slot].store(((now_ms as u64) << 32) | (bytes as u32 as u64), Ordering::Relaxed);
    bytes
}

/// Cached `mallinfo()`: newlib's mallinfo walks the heap metadata, and the frame
/// loop only reads the used/free heap watermark, not a per-frame census.
pub fn heap_info() -> Mallinfo {
    use core::sync::atomic::{AtomicU32, Ordering};
    static STAMP: AtomicU32 = AtomicU32::new(0);
    static UORD: AtomicU32 = AtomicU32::new(0);
    static FORD: AtomicU32 = AtomicU32::new(0);
    let now_ms = (unsafe { sceKernelGetSystemTimeWide() } / 1000) as u32;
    let stamp = STAMP.load(Ordering::Relaxed);
    if stamp != 0 && now_ms.wrapping_sub(stamp) < 500 {
        return Mallinfo {
            uordblks: UORD.load(Ordering::Relaxed) as i32,
            fordblks: FORD.load(Ordering::Relaxed) as i32,
            ..Default::default()
        };
    }
    let info = unsafe { mallinfo() };
    STAMP.store(now_ms, Ordering::Relaxed);
    UORD.store(info.uordblks as u32, Ordering::Relaxed);
    FORD.store(info.fordblks as u32, Ordering::Relaxed);
    info
}

unsafe extern "C" {
    pub fn vglInit(mem_size: u32) -> i32;
    pub fn vglInitExtended(display_num: u32, width: u32, height: u32, ram_threshold: u32, msaa: u32) -> i32;
    /// The temporary-data circular pool carved from the RAM pool at init; must be
    /// called before `vglInit*` (default 32 MiB, far more than the VBO draw path needs).
    pub fn vglSetCircularPoolSize(size: u32);
    pub fn vglSwapBuffers(wait_vblank: u8);
    pub fn vglEnd();

    /// Free bytes in a vitaGL memory kind (`vglMemType`): 0 CDRAM/VRAM, 1 RAM pool,
    /// 4 newlib heap, 5 all. Vita3K stubs this to 0; use [`mallinfo`] for the heap.
    pub fn vglMemFree(kind: u32) -> usize;
    /// Total bytes of a vitaGL memory kind: the companion to `vglMemFree`, whose
    /// mspace stats held steady while pools filled on device.
    pub fn vglMemTotal(kind: u32) -> usize;
    pub fn mallinfo() -> Mallinfo;

    pub fn glColorMaterial(face: u32, mode: u32);
    pub fn glMaterialfv(face: u32, pname: u32, params: *const f32);
    pub fn glMaterialf(face: u32, pname: u32, param: f32);
    pub fn glLightModelfv(pname: u32, params: *const f32);
    pub fn glClearColor(red: f32, green: f32, blue: f32, alpha: f32);
    pub fn glClear(mask: u32);
    pub fn glViewport(x: i32, y: i32, width: i32, height: i32);
    pub fn glGetError() -> u32;
    pub fn glEnable(cap: u32);
    pub fn glDisable(cap: u32);
    pub fn glDepthFunc(func: u32);
    pub fn glDepthMask(flag: u8);
    pub fn glCullFace(mode: u32);
    pub fn glBlendFunc(sfactor: u32, dfactor: u32);

    pub fn glGenBuffers(n: i32, buffers: *mut u32);
    pub fn glBindBuffer(target: u32, buffer: u32);
    pub fn glBufferData(target: u32, size: isize, data: *const c_void, usage: u32);
    pub fn glDeleteBuffers(n: i32, buffers: *const u32);

    pub fn glGenTextures(n: i32, textures: *mut u32);
    pub fn glBindTexture(target: u32, texture: u32);
    pub fn glTexParameteri(target: u32, pname: u32, param: i32);
    pub fn glTexImage2D(
        target: u32,
        level: i32,
        internalformat: i32,
        width: i32,
        height: i32,
        border: i32,
        format: u32,
        type_: u32,
        pixels: *const c_void,
    );
    pub fn glCompressedTexImage2D(
        target: u32,
        level: i32,
        internalformat: u32,
        width: i32,
        height: i32,
        border: i32,
        imageSize: i32,
        data: *const c_void,
    );
    pub fn glDeleteTextures(n: i32, textures: *const u32);

    pub fn glCreateShader(type_: u32) -> u32;
    pub fn glShaderSource(shader: u32, count: i32, string: *const *const u8, length: *const i32);
    pub fn glCompileShader(shader: u32);
    pub fn glGetShaderiv(shader: u32, pname: u32, params: *mut i32);
    pub fn glGetShaderInfoLog(shader: u32, bufSize: i32, length: *mut i32, infoLog: *mut u8);
    pub fn glDeleteShader(shader: u32);

    pub fn glCreateProgram() -> u32;
    pub fn glAttachShader(program: u32, shader: u32);
    pub fn glBindAttribLocation(program: u32, index: u32, name: *const u8);
    pub fn glLinkProgram(program: u32);
    pub fn glGetProgramiv(program: u32, pname: u32, params: *mut i32);
    pub fn glGetProgramInfoLog(program: u32, bufSize: i32, length: *mut i32, infoLog: *mut u8);
    pub fn glUseProgram(program: u32);
    pub fn glDeleteProgram(program: u32);

    pub fn glGetUniformLocation(program: u32, name: *const u8) -> i32;
    pub fn glUniform1i(location: i32, v0: i32);
    pub fn glUniform1f(location: i32, v0: f32);
    pub fn glUniform3f(location: i32, v0: f32, v1: f32, v2: f32);
    pub fn glUniform4f(location: i32, v0: f32, v1: f32, v2: f32, v3: f32);
    pub fn glUniformMatrix4fv(location: i32, count: i32, transpose: u8, value: *const f32);

    pub fn glEnableVertexAttribArray(index: u32);
    pub fn glDisableVertexAttribArray(index: u32);
    pub fn glVertexAttribPointer(
        index: u32,
        size: i32,
        type_: u32,
        normalized: u8,
        stride: i32,
        pointer: *const c_void,
    );

    pub fn glDrawElements(mode: u32, count: i32, type_: u32, indices: *const c_void);

    pub fn glMatrixMode(mode: u32);
    pub fn glLoadMatrixf(m: *const f32);
    pub fn glEnableClientState(array: u32);
    pub fn glDisableClientState(array: u32);
    pub fn glVertexPointer(size: i32, type_: u32, stride: i32, pointer: *const c_void);
    pub fn glNormalPointer(type_: u32, stride: i32, pointer: *const c_void);
    pub fn glColor4f(red: f32, green: f32, blue: f32, alpha: f32);
    pub fn glColorPointer(size: i32, type_: u32, stride: i32, pointer: *const c_void);
    pub fn glTexCoordPointer(size: i32, type_: u32, stride: i32, pointer: *const c_void);
    pub fn glAlphaFunc(func: u32, ref_: f32);
    pub fn glLightfv(light: u32, pname: u32, params: *const f32);
    pub fn glFogf(pname: u32, param: f32);
    pub fn glFogi(pname: u32, param: i32);
    pub fn glFogfv(pname: u32, params: *const f32);
}
