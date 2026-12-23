//! The run-time settable constants of the accumulator code. They are listed
//! with the other search parameters in `sekirei_core::search::params`, whose
//! `set` passes their values on to [`set`].

macro_rules! tunables {
    ($( $(#[$doc:meta])* $name:ident / $cell:ident = $default:expr; )*) => {
        $(
            #[cfg(feature = "tune")]
            static $cell: std::sync::atomic::AtomicI32 =
                std::sync::atomic::AtomicI32::new($default);

            $(#[$doc])*
            #[allow(non_snake_case)]
            #[inline(always)]
            pub fn $name() -> i32 {
                #[cfg(feature = "tune")]
                return $cell.load(std::sync::atomic::Ordering::Relaxed);
                #[cfg(not(feature = "tune"))]
                return $default;
            }
        )*

        /// Sets `name` to an already range-checked value. Returns false for
        /// other names, and always without the `tune` feature.
        pub fn set(name: &str, value: i32) -> bool {
            #[cfg(feature = "tune")]
            return match name {
                $( stringify!($name) => {
                    $cell.store(value, std::sync::atomic::Ordering::Relaxed);
                    true
                } )*
                _ => false,
            };
            #[cfg(not(feature = "tune"))]
            {
                let _ = (name, value);
                false
            }
        }
    };
}

tunables! {
    /// NNUE refresh after a king move starts from the accumulator kept for the
    /// new king square (1) or rebuilds from scratch (0). Same values either way.
    NNUE_FINNY / FINNY = 1;
    /// Update the Finny entry in place and copy its result to the caller once.
    NNUE_FINNY_INPLACE / FINNY_INPLACE = 0;
    /// Fuse four HalfKP refresh feature columns in one accumulator traversal.
    NNUE_REFRESH_TILE / REFRESH_TILE = 0;
}
