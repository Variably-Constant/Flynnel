//! Checks the types that one thread at a time may use.
//!
//! Each one has methods that take `&self` and are right only while no other
//! thread calls them. The compiler enforces that when the type is not `Sync`,
//! and a handle that can move to another thread is `Send`.

use crate::sched::adaptive_worker::{AdaptiveStealer, AdaptiveWorker};
use crate::sched::chase_lev_local::{Stealer, Worker};
use crate::sched::fcl_local::{FclStealer, SchedFclDeque};
use crate::sched::fcl_worker::FclWorker;
use crate::sched::flynnel_ring::FlynnelRing;
use crate::sched::flynnel_ring_composed::{ComposedMpscConsumer, GridConsumer, GridProducer};
use crate::sched::flynnel_ring_mpsc::{MpscConsumer, MpscProducer};
use crate::sched::flynnel_ring_spsc::{Consumer, Producer};
use crate::sched::khl_local::{KhlStealer, SchedKhlDeque};
use crate::sched::khl_worker::KhlWorker;

/// Whether a type is `Send`, and whether it is `Sync`.
///
/// Each constant of `Probe` exists only for a type with that trait and is
/// used in place of the one from `Otherwise`.
macro_rules! send_and_sync {
    ($t:ty) => {{
        struct Probe<T>(core::marker::PhantomData<T>);
        #[allow(dead_code)]
        trait Otherwise {
            const SEND: bool = false;
            const SYNC: bool = false;
        }
        impl<T> Otherwise for Probe<T> {}
        #[allow(dead_code)]
        impl<T: Send> Probe<T> {
            const SEND: bool = true;
        }
        #[allow(dead_code)]
        impl<T: Sync> Probe<T> {
            const SYNC: bool = true;
        }
        (stringify!($t), <Probe<$t>>::SEND, <Probe<$t>>::SYNC)
    }};
}

#[test]
fn a_handle_with_one_owner_can_move_and_cannot_be_shared() {
    for (name, send, sync) in [
        send_and_sync!(Producer<u64>),
        send_and_sync!(Consumer<u64>),
        send_and_sync!(MpscConsumer<u64>),
        send_and_sync!(ComposedMpscConsumer<u64>),
        send_and_sync!(GridProducer<u64>),
        send_and_sync!(GridConsumer<u64>),
        send_and_sync!(Worker<u64>),
        send_and_sync!(SchedFclDeque),
        send_and_sync!(SchedKhlDeque),
        send_and_sync!(FclWorker),
        send_and_sync!(KhlWorker),
        send_and_sync!(AdaptiveWorker),
    ] {
        assert!(send, "{name} cannot move to another thread");
        assert!(!sync, "two threads can share {name}");
    }
}

#[test]
fn a_handle_for_many_threads_can_be_shared() {
    for (name, send, sync) in [
        send_and_sync!(FlynnelRing<u64>),
        send_and_sync!(MpscProducer<u64>),
        send_and_sync!(Stealer<u64>),
        send_and_sync!(FclStealer),
        send_and_sync!(KhlStealer),
        send_and_sync!(AdaptiveStealer),
    ] {
        assert!(send && sync, "{name}: Send {send}, Sync {sync}");
    }
}

/// An item that cannot move between threads keeps every handle on the thread
/// that made it.
#[test]
fn an_item_that_cannot_move_keeps_its_handles_on_one_thread() {
    type Item = std::rc::Rc<u64>;
    for (name, send, sync) in [
        send_and_sync!(Producer<Item>),
        send_and_sync!(Consumer<Item>),
        send_and_sync!(MpscConsumer<Item>),
        send_and_sync!(MpscProducer<Item>),
        send_and_sync!(FlynnelRing<Item>),
        send_and_sync!(Worker<Item>),
        send_and_sync!(Stealer<Item>),
    ] {
        assert!(!send && !sync, "{name}: Send {send}, Sync {sync}");
    }
}
