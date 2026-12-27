//! Source-visible capabilities of each native execution environment.

use crate::value::ValueType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeProfile {
    Scalar,
    Firmware,
    Kernel,
    Linux,
    Windows,
    LocalInspection,
}

impl NativeProfile {
    pub(crate) const fn native_addresses(self) -> bool {
        matches!(self, Self::Linux | Self::Windows | Self::Kernel)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeStatement {
    Pause,
    Fence,
    Breakpoint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MapField {
    Type,
    Physical,
    Virtual,
    Pages,
    Attributes,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegionWidth {
    Byte,
    Word,
    Dword,
    Qword,
}

impl RegionWidth {
    pub(crate) const fn bytes(self) -> u32 {
        match self {
            Self::Byte => 1,
            Self::Word => 2,
            Self::Dword => 4,
            Self::Qword => 8,
        }
    }

    const fn value_type(self) -> ValueType {
        match self {
            Self::Byte => ValueType::U8,
            Self::Word => ValueType::U16,
            Self::Dword => ValueType::U32,
            Self::Qword => ValueType::U64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeValueOp {
    AddressOf,
    Load64,
    Exchange64,
    CompareExchange64,
    FetchAdd64,
    FetchSub64,
    FetchAnd64,
    FetchOr64,
    FetchXor64,
    VolatileLoad(RegionWidth),
    VolatileStore(RegionWidth),
    MoveBytes,
    MapCount,
    Map(MapField),
    DebugByte,
    CpuId,
    Timestamp,
    ReadCr3,
}

impl NativeValueOp {
    pub(crate) const fn arity(self) -> usize {
        match self {
            Self::AddressOf
            | Self::Load64
            | Self::VolatileLoad(_)
            | Self::Map(_)
            | Self::DebugByte => 1,
            Self::Exchange64
            | Self::FetchAdd64
            | Self::FetchSub64
            | Self::FetchAnd64
            | Self::FetchOr64
            | Self::FetchXor64
            | Self::VolatileStore(_) => 2,
            Self::CompareExchange64 | Self::MoveBytes | Self::CpuId => 3,
            Self::MapCount | Self::Timestamp | Self::ReadCr3 => 0,
        }
    }

    pub(crate) const fn parameter_type(self, index: usize) -> ValueType {
        match self {
            Self::VolatileStore(width) if index == 1 => width.value_type(),
            Self::VolatileLoad(_) | Self::VolatileStore(_) | Self::MoveBytes => ValueType::Usize,
            _ => ValueType::Integer,
        }
    }

    pub(crate) const fn result_type(self) -> ValueType {
        match self {
            Self::VolatileLoad(width) => width.value_type(),
            Self::AddressOf | Self::MoveBytes => ValueType::Usize,
            _ => ValueType::Integer,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeIntrinsic {
    Statement(NativeStatement),
    Value(NativeValueOp),
}

impl NativeIntrinsic {
    pub(crate) fn named(name: &str) -> Option<Self> {
        use NativeIntrinsic::{Statement, Value};
        use RegionWidth::{Byte, Dword, Qword, Word};
        Some(match name {
            "x86_pause" => Statement(NativeStatement::Pause),
            "kernel_fence" => Statement(NativeStatement::Fence),
            "x86_breakpoint" => Statement(NativeStatement::Breakpoint),
            "qemu_debug_byte" => Value(NativeValueOp::DebugByte),
            "address_of" => Value(NativeValueOp::AddressOf),
            "kernel_load64" => Value(NativeValueOp::Load64),
            "kernel_exchange64" => Value(NativeValueOp::Exchange64),
            "kernel_fetch_add64" => Value(NativeValueOp::FetchAdd64),
            "kernel_fetch_sub64" => Value(NativeValueOp::FetchSub64),
            "kernel_fetch_and64" => Value(NativeValueOp::FetchAnd64),
            "kernel_fetch_or64" => Value(NativeValueOp::FetchOr64),
            "kernel_fetch_xor64" => Value(NativeValueOp::FetchXor64),
            "kernel_compare_exchange64" => Value(NativeValueOp::CompareExchange64),
            "kernel_volatile_load_u8" => Value(NativeValueOp::VolatileLoad(Byte)),
            "kernel_volatile_load_u16" => Value(NativeValueOp::VolatileLoad(Word)),
            "kernel_volatile_load_u32" => Value(NativeValueOp::VolatileLoad(Dword)),
            "kernel_volatile_load_u64" => Value(NativeValueOp::VolatileLoad(Qword)),
            "kernel_volatile_store_u8" => Value(NativeValueOp::VolatileStore(Byte)),
            "kernel_volatile_store_u16" => Value(NativeValueOp::VolatileStore(Word)),
            "kernel_volatile_store_u32" => Value(NativeValueOp::VolatileStore(Dword)),
            "kernel_volatile_store_u64" => Value(NativeValueOp::VolatileStore(Qword)),
            "kernel_move_bytes" => Value(NativeValueOp::MoveBytes),
            "kernel_map_count" => Value(NativeValueOp::MapCount),
            "kernel_map_type" => Value(NativeValueOp::Map(MapField::Type)),
            "kernel_map_physical" => Value(NativeValueOp::Map(MapField::Physical)),
            "kernel_map_virtual" => Value(NativeValueOp::Map(MapField::Virtual)),
            "kernel_map_pages" => Value(NativeValueOp::Map(MapField::Pages)),
            "kernel_map_attributes" => Value(NativeValueOp::Map(MapField::Attributes)),
            "x86_cpuid" => Value(NativeValueOp::CpuId),
            "x86_read_tsc" => Value(NativeValueOp::Timestamp),
            "x86_read_cr3" => Value(NativeValueOp::ReadCr3),
            _ => return None,
        })
    }

    pub(crate) const fn available(self, profile: NativeProfile) -> bool {
        // Only these unprivileged queries are shared with the desktop
        // executables. Their argument checks and ABI preservation are still
        // enforced by the emitter; other kernel operations stay unavailable.
        if matches!(
            self,
            Self::Value(NativeValueOp::Timestamp | NativeValueOp::CpuId)
        ) && matches!(profile, NativeProfile::Linux | NativeProfile::Windows)
        {
            return true;
        }
        if matches!(self, Self::Value(NativeValueOp::AddressOf)) {
            return profile.native_addresses() || matches!(profile, NativeProfile::LocalInspection);
        }
        matches!(profile, NativeProfile::Kernel)
            || matches!(
                (self, profile),
                (
                    Self::Statement(NativeStatement::Pause),
                    NativeProfile::Firmware | NativeProfile::Linux | NativeProfile::Windows
                )
            )
    }

    pub(crate) const fn arity(self) -> usize {
        match self {
            Self::Statement(_) => 0,
            Self::Value(operation) => operation.arity(),
        }
    }
}
