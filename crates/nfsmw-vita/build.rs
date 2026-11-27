fn main() {
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("vita") {
        let vitasdk = std::env::var("VITASDK").unwrap_or_else(|_| "/home/misha/vitasdk".to_string());
        println!("cargo:rustc-link-search=native={}/arm-vita-eabi/lib", vitasdk);

        // vitaGL and helper libraries
        println!("cargo:rustc-link-lib=static=vitaGL");
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=static=vitashark");
        println!("cargo:rustc-link-lib=static=SceShaccCgExt");
        println!("cargo:rustc-link-lib=static=mathneon");

        // VitaSDK stubs
        println!("cargo:rustc-link-lib=SceShaccCg_stub");
        println!("cargo:rustc-link-lib=taihen_stub");
        println!("cargo:rustc-link-lib=SceGxm_stub");
        println!("cargo:rustc-link-lib=SceDisplay_stub");
        println!("cargo:rustc-link-lib=SceCtrl_stub");
        println!("cargo:rustc-link-lib=SceAudio_stub");
        println!("cargo:rustc-link-lib=ScePower_stub");
        println!("cargo:rustc-link-lib=SceCommonDialog_stub");
        println!("cargo:rustc-link-lib=SceAppMgr_stub");
        println!("cargo:rustc-link-lib=SceKernelDmacMgr_stub");
        println!("cargo:rustc-link-lib=SceSysmodule_stub");
    }
}
