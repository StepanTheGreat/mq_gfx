use proc_macro2::TokenStream as TokenStream2;
use proc_macro2::TokenTree;
use proc_macro::{TokenStream};

use quote::quote;


/// TODO: Document the damn macro
#[proc_macro_derive(Uniforms)]
pub fn derive_uniforms(input: TokenStream) -> TokenStream {
    let item = venial::parse_item(TokenStream2::from(input))
        .expect("Failed to parse the event item");

    let vertex = item.as_struct()
        .unwrap_or_else(|| panic!("The Uniforms derive macro only supports structs"));

    let ident = item.name().unwrap();

    let mut textures: Vec<String> = Vec::new();
    let mut uniforms: Vec<TokenStream2> = Vec::new();

    for (name, ty) in vertex.field_names().into_iter().zip(vertex.field_types()) {
        match &ty.tokens[0] {
            TokenTree::Group(group) => {
                // This is an array
                let mut tokens = group.stream().into_iter();

                // `Ident`
                let ty = tokens.next().unwrap();
                
                // `;`
                let _ = tokens.next();

                // `Literal`
                let count = tokens.next().unwrap();

                uniforms.push(quote! {
                    miniquad::UniformDesc::new(#name, <#ty>::UNIFORM_FORMAT).array(#count)
                })
            },
            TokenTree::Ident(ty) => {
                // This is an individual type

                 if ty.to_string() == "TextureSlot" {
                    // If this is a texture slot - add it to the textures list
                    textures.push(name);
                } else {
                    // In any other case it's a uniform
                    uniforms.push(quote! {
                        miniquad::UniformDesc::new(#name, <#ty>::UNIFORM_FORMAT)
                    })
                }
            },
            _ => {}
        }
    }

    quote! {
        use ::mq_gfx::AsUniformFormat as _AsUniformFormat;

        impl ::mq_gfx::Uniforms for #ident {
            const TEXTURES: &[&str] = &[ #(#textures),* ];
            
            fn uniforms() -> Vec<miniquad::UniformDesc> {
                vec![
                    #(#uniforms),*
                ]
            }
        }
    }.into()
}


/// A procedural macro for definining graphics vertex types, their attributes and automatically
/// implementing the [`Vertex`] trait.
/// 
/// To specify the vertex step mode, use the `#[step_mode(...)]` attribute, where you can either use `per_vertex`
/// or `per_instance` arguments.
/// 
/// # Example
/// ```
/// use bytemuck::{Pod, Zeroable};
/// 
/// #[repr(C)]
/// #[derive(Clone, Copy, Vertex, Pod, Zeroable)]
/// #[step_mode(per_vertex)]
/// struct MyVertex {
///     in_position: [f32; 3],
///     in_color: [f32; 3]
/// }
/// ```
/// 
/// ### Is essentially equal to:
///
/// ```
/// use bytemuck::{Pod, Zeroable};
/// 
/// #[repr(C)]
/// #[derive(Clone, Copy, Pod, Zeroable)]
/// struct MyVertex {
///     in_position: [f32; 3],
///     in_color: [u8; 4]
/// }
/// 
/// impl Vertex for MyVertex {
///     const STEP_MODE: miniquad::VertexStep = miniquad::VertexStep::PerVertex;
/// 
///     const ATTRIBUTES: &[miniquad::VertexAttribute] = &[
///         miniquad::VertexAttribute::new("in_position", miniquad::VertexFormat::Float3),
///         miniquad::VertexAttribute::new("in_color", miniquad::VertexFormat::Byte4),
///     ];
/// }
/// ```
/// 
/// The most obvious benefit here is the stable naming and order across attributes - you can't possibly mess
/// those up when using this macro! Another HUGE benefit is the fact that all possible vertex types already contain
/// all their encoded vertex formats, so you don't have to fix those manually as well!
#[proc_macro_derive(Vertex, attributes(step_mode))]
pub fn derive_vertex(input: TokenStream) -> TokenStream {
    let item = venial::parse_item(TokenStream2::from(input))
        .expect("Failed to parse the event item");

    let vertex = item.as_struct()
        .unwrap_or_else(|| panic!("The Vertex derive macro only supports structs"));

    let step_mode = vertex.attributes.iter().find_map(|attr| {
        if attr.get_single_path_segment().unwrap().to_string() == "step_mode" {
            let value = attr.get_value_tokens()[0].to_string();

            if value == "per_vertex" {
                return Some(quote! { PerVertex });
            } else if value == "per_instance" {
                return Some(quote! { PerInstance });
            }
        };

        None
    }).unwrap_or_else(|| panic!("Expected to find the vertex step mode via `#[step_mode(per_vertex)]` or  `#[step_mode(per_instance)]`"));

    let ident = item.name().unwrap();

    let mut vertex_attrs = Vec::new();
    for (name, ty) in vertex.field_names().into_iter().zip(vertex.field_types()) {
        vertex_attrs.push(quote! {
            miniquad::VertexAttribute::new(#name, <#ty>::VERTEX_FORMAT)
        });
    }

    quote! {
        use ::mq_gfx::AsVertexFormat as _AsVertexFormat;

        impl ::mq_gfx::Vertex for #ident {
            const STEP_MODE: miniquad::VertexStep = miniquad::VertexStep::#step_mode;
            
            const ATTRIBUTES: &[miniquad::VertexAttribute] = &[
                #(#vertex_attrs),*
            ];
        }
    }.into()
}
