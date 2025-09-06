# miniquad-gfx
## Simple abstractions over miniquad's graphics API

This crate allows you to be more expressive in your graphics programming by utilising type parameters, traits, garbage collection for GPU
objects and much more. This in turn produces much more expressive, shorter and less bug-prone code.

Check out the examples directory to understand how to use this crate.


## Some notes
When specifying custom GPU structures (vertices or uniforms), this crate requires the use of `bytemuck`. 
For now this project doesn't export its own `bytemuck` dependency, 
so you must choose the one that matches the version of this crate's yourself (using `cargo tree` for example)


## Compatibility table
| mq_gfx version | miniquad version |
| -------------- | ---------------- |
| 0.1.0          | 0.4.8            | 

## Licensing
This crate is licensed under both MIT and Apache-2.0, under your choice.