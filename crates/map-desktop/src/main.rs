mod app;
mod hull_demo;
mod palette;
mod patina_demo;
mod poc_rig; // TEMP

use app::App;
use winit::event_loop::EventLoop;

fn main() {
    env_logger::init();

    let event_loop = EventLoop::new().unwrap();
    let mut app = App::default();
    event_loop.run_app(&mut app).unwrap();
}
